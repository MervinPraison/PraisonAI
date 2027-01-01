#!/usr/bin/env python3
"""PraisonAI performance benchmark suite: orchestrator.

Measures the 21 agreed metrics (see METRICS.md) for PraisonAI and competitor
frameworks, each in its own clean virtual environment, against an instant
mock LLM server (and optionally a real model with --live).

    python src/praisonai/benchmarks/suite/bench.py run --profile standard
    python src/praisonai/benchmarks/suite/bench.py run --profile quick --frameworks praisonaiagents-A,praisonaiagents-B
    python src/praisonai/benchmarks/suite/bench.py report results/<run>/results.json
    python src/praisonai/benchmarks/suite/bench.py compare old/results.json new/results.json

Needs: Python 3.10+, network access to PyPI, and either ``uv`` (preferred, to
provision the pinned Python) or the pinned Python on PATH. Optional: docker
(#17), cloc (#20), node/npx (#21 jscpd and the npm target), cargo (Rust).
The orchestrator itself uses only the standard library; its measurement
tools (pyperf, pip-audit, tiktoken, psutil) live in a separate tools venv.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import datetime as dt
import gzip
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenarios  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]  # src/praisonai/benchmarks/suite -> repository root
IS_WIN = os.name == "nt"

PROFILES = {
    # Before/after check: PraisonAI A vs B (+ A/A noise repeat), interleaved.
    "quick": dict(frameworks="praisonaiagents-A,praisonaiagents-B", rounds=5,
                  pyperf="--processes 6 --values 3 --warmups 1", startup_rounds=3,
                  install_repeats=1, single_n=100, tool_n=50, flow_n=20, warmup=10,
                  conc_levels="1,4,16,32", conc_per_slot=10, soak_n=1000, history_turns=100,
                  first_task_runs=5, container=False, static=True, vulns=True, rust=False, npm=False,
                  aa="praisonaiagents-A"),
    # Baseline: every framework, everything except containers.
    "standard": dict(frameworks="all", rounds=5, pyperf="--processes 7 --values 3 --warmups 1", startup_rounds=3,
                     install_repeats=1, single_n=200, tool_n=100, flow_n=30, warmup=20,
                     conc_levels="1,4,16,32", conc_per_slot=25, soak_n=3000, history_turns=200,
                     first_task_runs=10, container=False, static=True, vulns=True, rust=True, npm=True),
    # Fast path: B (the default) vs C (same checkout, PRAISONAI_NATIVE=0, openai SDK), with a C/C noise repeat (C is the baseline).
    "native": dict(frameworks="praisonaiagents-B,praisonaiagents-C,openai-direct", rounds=7,
                   pyperf="--processes 8 --values 3 --warmups 1", startup_rounds=3,
                   install_repeats=1, single_n=100, tool_n=50, flow_n=20, warmup=10,
                   conc_levels="1,4,16,32", conc_per_slot=25, soak_n=1000, history_turns=100,
                   first_task_runs=20, container=False, static=False, vulns=False, rust=False, npm=False,
                   aa="praisonaiagents-C"),
    # Release check: more repeats, containers, more pyperf processes.
    "full": dict(frameworks="all", rounds=7, pyperf="--processes 8 --values 3 --warmups 1", startup_rounds=5,
                 install_repeats=3, single_n=500, tool_n=200, flow_n=50, warmup=50,
                 conc_levels="1,4,16,32,128", conc_per_slot=50, soak_n=10000, history_turns=200,
                 first_task_runs=20, container=True, static=True, vulns=True, rust=True, npm=True),
}
# Opt-in: the routes, many-agent runs and command line that the 21 metrics leave out.
PROFILES["scenarios"] = dict(
    PROFILES["native"], aa="", footprint=False, workloads=",".join(["first_task", *scenarios.SCENARIOS]),
    frameworks="praisonaiagents-B,praisonaiagents-C,openai-direct,praisonai-B,praisonai-C", many_rounds=7, cli_runs=10)

BENCH_ENV = {
    # Telemetry and update checks off for every framework, so the comparison is
    # fair and no run phones home. Anything still trying is caught by the
    # mock's proxy sink and reported as outbound attempts.
    "PRAISONAI_TELEMETRY_DISABLED": "true",
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
    "AGNO_TELEMETRY": "false",
    "LANGCHAIN_TRACING_V2": "false",
    "LANGSMITH_TRACING": "false",
    "PYDANTIC_AI_NO_VERSION_CHECK": "1",
    "ANONYMIZED_TELEMETRY": "false",
    "DO_NOT_TRACK": "1",
    "OPENAI_API_KEY": "sk-bench-0000000000000000000000000000000000000000",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "",
}


# ------------------------------------------------------------------ utils

def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


_CREDENTIAL_PROXY_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "ftp_proxy",
)
_URL_CRED_RE = re.compile(
    r"(\b(?:https?|ftp|socks4a?|socks5h?)://)([^/\s\"'<>,]+@)",
    re.IGNORECASE,
)


def _extract_proxy_userinfo(raw: str) -> str:
    """Extract userinfo before ``@`` from a proxy URL even if password contains ``#``, ``?``, or ``/``."""
    remainder = raw.split("://", 1)[1] if "://" in raw else raw
    if "@" not in remainder:
        return ""
    userinfo, _, after_at = remainder.rpartition("@")
    if not userinfo or not after_at:
        return ""
    return userinfo


def _redact_proxy_credentials(text: str, env: dict[str, str] | None = None) -> str:
    """Redact ``user:pass@`` from configured proxy URLs and scheme-prefixed URLs across ``text``.

    Operates on the full text before any truncation slice so credentials
    straddling a slice boundary cannot survive. Intentionally ignores
    ``NO_PROXY`` / ``no_proxy``.
    """
    if not text:
        return text
    src = os.environ if env is None else env
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        if candidate and candidate != "@" and candidate not in seen:
            seen.add(candidate)
            tokens.append(candidate)

    for var in _CREDENTIAL_PROXY_VARS:
        raw = (src.get(var) or "").strip()
        if not raw or "@" not in raw:
            continue
        userinfo = _extract_proxy_userinfo(raw)
        if not userinfo:
            continue
        unquoted = urllib.parse.unquote(userinfo)
        _add(f"{userinfo}@")
        _add(f"{unquoted}@")
        _add(f"{urllib.parse.quote(userinfo, safe='')}@")
        _add(f"{urllib.parse.quote(unquoted, safe='')}@")
        for form in (userinfo, unquoted):
            if ":" in form:
                user, _, pw = form.partition(":")
                _add(f"{urllib.parse.quote(user, safe='')}:{urllib.parse.quote(pw, safe='')}@")

    # Longest first so a shorter substring never leaves a partial credential behind.
    for token in sorted(tokens, key=len, reverse=True):
        text = text.replace(token, "[REDACTED]@")

    # Generic scheme-prefixed URL credential scrub (e.g. different encoding or
    # credentials sourced from .docker/config.json / pip.conf). Never touches NO_PROXY.
    return _URL_CRED_RE.sub(r"\1[REDACTED]@", text)


def run(cmd, *, env=None, timeout=1800, cwd=None, check=True, capture=True) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], env=env, timeout=timeout, cwd=cwd, text=True,
                       stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None)
    if check and r.returncode != 0:
        safe_stderr = _redact_proxy_credentials(r.stderr or "", env)[-3000:]
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}\n"
                           f"{safe_stderr}")
    return r


def run_worker(cmd, *, env, timeout, cwd, out: Path, who: str = "worker") -> dict:
    """Run one workload process; a crash or a timeout becomes an error result, not an abort of the suite."""
    out.unlink(missing_ok=True)
    t = time.perf_counter()
    try:
        r = run(cmd, env=env, timeout=timeout, check=False, cwd=cwd)
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"{who} timed out after {timeout} s"}
    wall = time.perf_counter() - t
    if not out.exists():
        safe_stderr = _redact_proxy_credentials(r.stderr or "", env)[-1500:]
        return {"status": "error", "error": f"{who} exited {r.returncode} without output",
                "stderr": safe_stderr}
    try:
        res = json.loads(out.read_text())
    except (OSError, ValueError) as e:  # e.g. a crash while writing
        return {"status": "error", "error": f"{who} exited {r.returncode} with unreadable output: {e}"[:500]}
    finally:
        out.unlink(missing_ok=True)
    res["process_wall_s"] = wall
    return res


def timed(cmd, **kw) -> float:
    t = time.perf_counter()
    run(cmd, **kw)
    return time.perf_counter() - t


def dir_size(p: Path) -> tuple[int, int]:
    total = files = 0
    for root, _, fs in os.walk(p):
        for f in fs:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                try:
                    total += os.path.getsize(fp)
                    files += 1
                except OSError:
                    pass
    return total, files


def venv_python(v: Path) -> Path:
    return v / ("Scripts/python.exe" if IS_WIN else "bin/python")


def venv_bin(v: Path, name: str) -> Path:
    return v / ("Scripts" if IS_WIN else "bin") / (name + (".exe" if IS_WIN else ""))


def site_packages(v: Path) -> Path:
    out = run([venv_python(v), "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"]).stdout
    return Path(out.strip())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, method: str = "GET", timeout: int = 30):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, method=method), timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def pypi_json(name: str, version: str | None = None) -> dict | None:
    url = f"https://pypi.org/pypi/{name}/{version}/json" if version else f"https://pypi.org/pypi/{name}/json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            time.sleep(1 + attempt)
    return None


def summarize(values: list[float]) -> dict:
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0}
    def pct(p):
        k = (len(v) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)
    med = statistics.median(v)
    sd = statistics.stdev(v) if len(v) > 1 else 0.0
    return {"n": len(v), "median": med, "p95": pct(0.95), "min": v[0], "max": v[-1],
            "mean": statistics.fmean(v), "stdev": sd, "cv_pct": (100 * sd / statistics.fmean(v)) if statistics.fmean(v) else None,
            "samples": [round(x, 4) for x in values if x is not None][:5000]}


def rotated(items: list, r: int) -> list:
    """Round r starts at a different target, so no target always runs first (or right after another)."""
    k = r % len(items) if items else 0
    return items[k:] + items[:k]


def git_state(repo: Path) -> dict:
    with contextlib.suppress(Exception):
        return {"sha": run(["git", "-C", repo, "rev-parse", "HEAD"]).stdout.strip(),
                "dirty": bool(run(["git", "-C", repo, "status", "--porcelain"]).stdout.strip())}
    return {}


def env_with(extra: dict | None = None, proxy_port: int | None = None) -> dict:
    e = dict(os.environ)
    e.update(BENCH_ENV)
    for k in [k for k in e if k.upper().startswith("PRAISONAI_NATIVE")]:
        del e[k]  # only a target's own "env" may switch the native path off
    e.pop("PYTHONDONTWRITEBYTECODE", None)
    for k in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        e.pop(k, None)
    if proxy_port:
        sink = f"http://127.0.0.1:{proxy_port}"
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            e[k] = sink
        e["NO_PROXY"] = e["no_proxy"] = "127.0.0.1,localhost"
    if extra:
        e.update(extra)
    return e


# --------------------------------------------------------------- toolchain

class Toolchain:
    """Locates uv / the pinned Python and builds the tools venv."""

    def __init__(self, work: Path, py_version: str, wheels: Path | None = None):
        self.work = work
        self.wheels = wheels  # prebuilt wheels kept between runs (--wheels), by commit
        self._built: dict = {}
        self.uv = shutil.which("uv")
        self.py_version = py_version
        self.python = self._find_python()
        self.tools = work / "tools-venv"

    def _find_python(self) -> str:
        if self.uv:
            r = run([self.uv, "python", "find", self.py_version], check=False)
            if r.returncode != 0:
                run([self.uv, "python", "install", self.py_version])
                r = run([self.uv, "python", "find", self.py_version])
            return r.stdout.strip()
        cand = shutil.which(f"python{self.py_version}") or sys.executable
        return cand

    def make_venv(self, path: Path) -> Path:
        if path.exists():
            shutil.rmtree(path)
        run([self.python, "-m", "venv", path])
        # same pip in every venv, so install-time numbers compare like for like
        run([venv_python(path), "-m", "pip", "install", "-q", "--disable-pip-version-check",
             "--upgrade", "pip==26.3.1"], check=False)
        return path

    def wheel(self, src: Path, repo: Path) -> Path:
        """``src`` as a wheel: built once per run, or once per commit with --wheels (clean checkouts only)."""
        if src not in self._built:
            state = git_state(repo) if self.wheels else {}
            keep = state.get("sha") and not state["dirty"]
            out = (self.wheels / state["sha"][:12] if keep else self.work / "wheels" / str(len(self._built))) / src.name
            if not list(out.glob("*.whl")):
                log(f"building a wheel from {src}")
                part = self.work / f"wheel-{len(self._built)}"
                # Built from a copy: an in-place build writes to the checkout, and would pick up
                # deleted modules from an older build/ folder there.
                copy = part / src.name
                skip = {"build", "dist", ".venv", "venv", "node_modules"}  # at the top level only
                shutil.copytree(src, copy, symlinks=True, ignore=lambda d, names: {
                    n for n in names if n == "__pycache__" or (Path(d) == src and (n in skip or n.endswith(".egg-info")))})
                run([self.ensure_tools(), "-m", "pip", "wheel", "-q", "--no-deps", "-w", part, copy], timeout=900)
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(next(part.glob("*.whl")), out)
            self._built[src] = next(out.glob("*.whl"))
        return self._built[src]

    def ensure_tools(self) -> Path:
        if not venv_python(self.tools).exists():
            log("creating tools venv (pyperf, pip-audit, tiktoken, psutil)")
            self.make_venv(self.tools)
            run([venv_python(self.tools), "-m", "pip", "install", "-q", "--disable-pip-version-check",
                 "pyperf==2.11.0", "pip-audit==2.10.1", "tiktoken==0.14.0", "psutil==7.2.2"], check=False)
            run([venv_python(self.tools), "-m", "pip", "install", "-q", "--disable-pip-version-check",
                 "trustme==1.2.1"], check=False)  # certificates for the https scenarios
        return venv_python(self.tools)


# -------------------------------------------------------------- mock server

class Mock:
    def __init__(self, live_upstream: str | None = None, tls_dir: Path | None = None):
        self.port = free_port()
        self.tls_dir = tls_dir
        args = [sys.executable, "-I", HERE / "mockllm.py", "--port", str(self.port)]
        if tls_dir:
            self.tls_port = free_port()
            args += ["--tls-port", str(self.tls_port), "--tls-cert", tls_dir / "server.pem"]
        if live_upstream:
            args += ["--upstream", live_upstream]
        self.proc = subprocess.Popen([str(a) for a in args], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        atexit.register(self.close)  # also stopped when the suite aborts with an exception
        deadline = time.monotonic() + 30  # by the clock: a try is instant while nothing listens
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                http_json(self.root + "/stats", timeout=2)
                return
            except Exception:
                time.sleep(0.05)
        self.close()
        raise RuntimeError("mock server did not start")

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def base_url(self) -> str:
        return self.root + "/v1"

    def stats(self) -> dict:
        return http_json(self.root + "/stats")

    def reset(self, **settings) -> None:
        """Zero the counters; settings: delay_ms, tools, chunks (see mockllm.py)."""
        http_json(self.root + "/reset?" + "&".join(f"{k}={v}" for k, v in settings.items()), "POST")

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ------------------------------------------------------------ python target

class PythonTarget:
    def __init__(self, spec: dict, tc: Toolchain, work: Path, cfg: dict, live: str | None):
        self.spec, self.tc, self.cfg, self.live = spec, tc, cfg, live
        self.id = spec["id"]
        self.dir = work / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.venv = self.dir / "venv"
        self.repo = Path(spec.get("repo") or REPO)  # another local checkout with --checkout
        self.install = [s.replace("{repo}", str(self.repo)) for s in spec["install"]]
        self.adapter = HERE / "adapters" / spec["adapter"]
        self.target_env = dict(spec.get("env") or {})  # per-target settings, e.g. PRAISONAI_NATIVE=0 for C
        self.result: dict = {"id": self.id, "label": spec["label"], "group": spec.get("group"),
                             "install_spec": spec["install"], "metrics": {}, "workloads": {},
                             "notes": [], "errors": []}
        if any("{repo}" in s for s in spec["install"]):
            self.result["checkout"] = git_state(self.repo)
        if self.target_env:
            self.result["target_env"] = dict(self.target_env)  # lets the report check what was asked
        self.mock: Mock | None = None
        # Every benchmarked process runs in an empty directory: some frameworks
        # read project files from the working directory (PraisonAI loads
        # AGENTS.md / CLAUDE.md rules into the system prompt), which would make
        # results depend on where the suite was started.
        self.cwd = self.dir / "cwd"
        self.cwd.mkdir(exist_ok=True)

    @property
    def py(self) -> Path:
        return venv_python(self.venv)

    def m(self, key: str, value, **extra) -> None:
        self.result["metrics"][key] = {"value": value, **extra}

    def err(self, where: str, e: Exception) -> None:
        log(f"  ! {self.id} {where}: {str(e).splitlines()[0][:200]}")
        self.result["errors"].append({"where": where, "error": str(e)[:2000]})

    # ---------------------------------------------------- install & footprint
    def build_wheels(self) -> None:
        """A local source tree (B) is built into a wheel first, so its install is timed
        and sized from a wheel exactly like the published release (A) is."""
        built = [str(self.tc.wheel(Path(i), self.repo)) if Path(i).is_dir() else i for i in self.install]
        if built != self.install:
            self.result["notes"].append("local source built into a wheel before the timed install")
            self.install = built

    def install_only(self) -> None:
        """Install without the footprint metrics (profiles with footprint=False)."""
        self.build_wheels()
        if self.tc.uv:
            run([self.tc.uv, "venv", "-q", "-p", self.tc.python, self.venv])
            run([self.tc.uv, "pip", "install", "-q", "--compile-bytecode", "-p", self.py, *self.install, "psutil==7.2.2"],
                timeout=3600)
        else:
            self.tc.make_venv(self.venv)
            run([self.py, "-m", "pip", "install", "-q", "--disable-pip-version-check", *self.install, "psutil==7.2.2"],
                timeout=3600)
        code = ("import json, sys; from importlib.metadata import version\n"
                "print(json.dumps({n: version(n) for n in sys.argv[1:]}))")
        self.result["versions"] = json.loads(run([self.py, "-c", code, *self.spec["primary"]]).stdout)

    def install_and_footprint(self) -> None:
        cfg = self.cfg
        pip_flags = ["--disable-pip-version-check", "--no-input", "--progress-bar", "off"]
        # Baseline: an empty venv with the same pip (subtracted from install size).
        base = self.tc.make_venv(self.dir / "base-venv")
        base_size, _ = dir_size(base)  # the whole environment, minus an empty one
        self.build_wheels()
        shutil.rmtree(base, ignore_errors=True)

        uncached, cached = [], []
        report = self.dir / "pip-report.json"
        for i in range(cfg["install_repeats"]):
            cache = self.dir / f"pip-cache-{i}"
            shutil.rmtree(cache, ignore_errors=True)
            self.tc.make_venv(self.venv)
            env = env_with({"PIP_CACHE_DIR": str(cache)})
            uncached.append(timed([self.py, "-m", "pip", "install", *pip_flags, "--report", report, *self.install],
                                  env=env, timeout=3600))
            warm = self.tc.make_venv(self.dir / "cached-venv")
            cached.append(timed([venv_python(warm), "-m", "pip", "install", *pip_flags, *self.install],
                                env=env, timeout=3600))
            shutil.rmtree(warm, ignore_errors=True)
            shutil.rmtree(cache, ignore_errors=True)
        self.m("m07_install_time_uncached_s", summarize(uncached)["median"], unit="s", tool="pip",
               runs=summarize(uncached), note="fresh venv and empty pip cache; network-dependent")
        self.m("m07_install_time_cached_s", summarize(cached)["median"], unit="s", tool="pip",
               runs=summarize(cached), note="fresh venv, warm pip cache from the uncached run")
        if self.tc.uv:
            with contextlib.suppress(Exception):
                v = self.dir / "uv-venv"
                run([self.tc.uv, "venv", "-q", "-p", self.tc.python, v])
                t = timed([self.tc.uv, "pip", "install", "-q", "--no-cache", "-p", venv_python(v), *self.install])
                self.m("x_install_time_uv_uncached_s", t, unit="s", tool="uv")
                shutil.rmtree(v, ignore_errors=True)

        size, files = dir_size(self.venv)
        self.m("m02_install_size_bytes", size - base_size, unit="bytes", files=files,
               note="whole virtual environment (packages, scripts, data) minus an empty venv with the same pip")
        run([self.py, "-m", "pip", "freeze", "--exclude-editable"], check=False)
        freeze = run([self.py, "-m", "pip", "freeze"]).stdout
        (self.dir / "freeze.txt").write_text(freeze)

        inv = json.loads(run([self.py, HERE / "helpers" / "inventory.py", ",".join(self.spec["primary"]),
                              *self.spec["install"]]).stdout)
        self.inventory = inv
        self.result["versions"] = {n: inv["versions"].get(n) for n in inv["top_level"]}
        self.m("m01_mandatory_dependencies", len(inv["mandatory"]), names=inv["mandatory"],
               selected_extras=inv.get("selected_extras") or None,
               with_selected_extras=inv.get("direct_requirements_with_selected_extras") or None)
        self.m("m08_transitive_dependencies", len(inv["transitive"]), names=inv["transitive"],
               total_installed=len(inv["installed"]))
        self._wheel_sizes(report)

    def _wheel_sizes(self, report_path: Path) -> None:
        rep = json.loads(report_path.read_text())
        primary = {p.lower().replace("_", "-") for p in self.spec["primary"]}
        wheel_primary, total, sdist_primary, unknown = 0, 0, 0, []
        wheel_files = {}
        for item in rep.get("install", []):
            md = item["metadata"]
            name = md["name"].lower().replace("_", "-")
            url = (item.get("download_info") or {}).get("url", "")
            fname = url.rsplit("/", 1)[-1]
            size = None
            if url.startswith("file:"):
                path = Path(urllib.request.url2pathname(url[5:]))
                if path.is_dir():  # local source tree: build the wheel to measure it
                    out = self.dir / "built-wheel"
                    shutil.rmtree(out, ignore_errors=True)
                    run([self.py, "-m", "pip", "wheel", "-q", "--no-deps", "-w", out, path], timeout=900)
                    whl = next(out.glob("*.whl"))
                    size, fname = whl.stat().st_size, whl.name
                    wheel_files[name] = whl
                elif path.exists():
                    size = path.stat().st_size
            else:
                meta = pypi_json(md["name"], md["version"])
                if meta:
                    for u in meta.get("urls", []):
                        if u["filename"] == fname:
                            size = u["size"]
                        if name in primary and u["packagetype"] == "sdist":
                            sdist_primary += u["size"]
            if size is None:
                unknown.append(name)
                continue
            total += size
            if name in primary:
                wheel_primary += size
                wheel_files.setdefault(name, url)
        self.m("m06_wheel_download_bytes", wheel_primary, unit="bytes",
               note="framework's own wheel(s) only, from PyPI metadata (or built from source)")
        self.m("x_total_download_bytes", total, unit="bytes", note="all resolved wheels incl. dependencies",
               unknown=unknown)
        if sdist_primary:
            self.m("x_source_archive_bytes", sdist_primary, unit="bytes")
        # wheel contents ranking for the primary wheel(s)
        rank = {}
        for name, src in wheel_files.items():
            try:
                if isinstance(src, Path):
                    whl = src
                else:
                    d = self.dir / "dl"
                    d.mkdir(exist_ok=True)
                    whl = d / src.rsplit("/", 1)[-1]
                    if not whl.exists():
                        urllib.request.urlretrieve(src, whl)
                rank[name] = json.loads(run([sys.executable, HERE / "helpers" / "wheel_contents.py", whl, "15"]).stdout)
            except Exception as e:
                self.err("wheel_contents", e)
        self.result["wheel_contents"] = rank

    def add_measurement_deps(self) -> None:
        run([self.py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "psutil==7.2.2"])

    # ---------------------------------------------------------------- static
    def static(self, tools_py: Path) -> None:
        files = [f for fs in self.inventory["files"].values() for f in fs
                 if "/tests/" not in f.replace("\\", "/") and "/test/" not in f.replace("\\", "/")
                 and not os.path.basename(f).startswith("test_")]
        listing = self.dir / "source-files.txt"
        listing.write_text("\n".join(files))
        # 20. Lines of code
        cloc = shutil.which("cloc")
        if cloc and files:
            try:
                out = json.loads(run([cloc, "--json", "--quiet", f"--list-file={listing}"]).stdout)
                py = out.get("Python", {})
                self.m("m20_lines_of_code", py.get("code"), unit="lines", tool="cloc",
                       comment=py.get("comment"), blank=py.get("blank"), files=py.get("nFiles"))
            except Exception as e:
                self.err("cloc", e)
        elif files:
            n = 0
            for f in files:
                with contextlib.suppress(Exception), open(f, encoding="utf-8", errors="ignore") as fh:
                    n += sum(1 for line in fh if line.strip() and not line.strip().startswith("#"))
            self.m("m20_lines_of_code", n, unit="lines", tool="builtin (non-blank, non-comment lines)")
        # 21. Code duplication
        value, extra = self._duplication(files)
        self.m("m21_code_duplication_pct", value, **extra)

    def _duplication(self, files: list[str]) -> tuple[float | None, dict]:
        """jscpd with fixed thresholds (70 tokens, 6 lines), the same for every framework."""
        npx = shutil.which("npx")
        if npx and files:
            try:
                src = self.dir / "dup-src"
                shutil.rmtree(src, ignore_errors=True)
                common = os.path.commonpath(files)
                for f in files:
                    dst = src / os.path.relpath(f, common)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst)
                outd = self.dir / "jscpd"
                run([npx, "--yes", "jscpd@5.4.3", "--silent", "--format", "python", "--min-tokens", "70",
                     "--min-lines", "6", "--reporters", "json", "--output", outd, src], timeout=1800, check=False)
                rep = json.loads((outd / "jscpd-report.json").read_text())
                tot = rep["statistics"]["total"]
                return round(tot["percentage"], 2), {
                    "unit": "% of lines", "tool": "jscpd 5.4.3 (min 70 tokens, 6 lines)",
                    "clones": tot.get("clones"), "duplicated_lines": tot.get("duplicatedLines"),
                    "lines": tot.get("lines")}
            except Exception as e:
                self.err("jscpd", e)
        return None, {"status": "n/a: npx (Node.js) not available" if not npx else "error"}

    # -------------------------------------------------------------- runtime
    def base_env(self) -> dict:
        extra = {**self.target_env, **({"BENCH_LIVE": "1"} if self.live else {})}
        return env_with(extra, proxy_port=self.mock.port)

    def worker(self, workload: str, params: dict, timeout: int = 3600, cwd: Path | None = None,
               route: str | None = None, blocked_log: Path | None = None) -> dict:
        """``route`` and ``blocked_log`` are for scenarios.py; the core workloads leave them out."""
        out = self.dir / f"w-{workload}-{time.time_ns()}.json"
        cmd = [self.py, HERE / "worker.py", "--adapter", self.adapter, "--workload", workload,
               "--base-url", self.mock.base_url, "--out", out, "--log", self.dir / f"log-{workload}.txt"]
        for k, v in params.items():
            cmd += ["--param", f"{k}={v}"]
        env = self.base_env()
        if route:
            env = scenarios.route_env(env, route, self.mock, blocked_log)
        if route in ("https", "stock"):
            cmd += ["--target-url", f"https://127.0.0.1:{self.mock.tls_port}/v1" if route == "https" else ""]
        return run_worker(cmd, env=env, timeout=timeout, cwd=cwd or self.cwd, out=out)

    def wants(self, workload: str) -> bool:
        return workload in self.spec.get("workloads", WORKLOAD_ORDER)

    def pyperf_command(self, tools_py: Path, name: str, argv: list) -> dict | None:
        out = self.dir / f"pyperf-{name}.json"
        out.unlink(missing_ok=True)
        cmd = [tools_py, "-m", "pyperf", "command", *self.cfg["pyperf"].split(), "--copy-env", "-q",
               "--name", name, "-o", out, *argv]
        try:
            run(cmd, env=env_with(self.target_env, proxy_port=self.mock.port if self.mock else None), timeout=3600,
                cwd=self.cwd)
            data = json.loads(out.read_text())
            vals = [v * 1e3 for r in data["benchmarks"][0]["runs"] for v in r.get("values", [])]
            # Startup is measured in several rounds interleaved across targets; the
            # metric is the summary of every value collected so far.
            acc = self.__dict__.setdefault("_pyperf_acc", {}).setdefault(name, [])
            acc.extend(vals)
            s = summarize(acc)
            s["unit"] = "ms"
            s["rounds"] = self.__dict__.setdefault("_pyperf_rounds", {}).get(name, 0) + 1
            self._pyperf_rounds[name] = s["rounds"]
            return s
        except Exception as e:
            self.err(f"pyperf {name}", e)
            return None


class NodeTarget(PythonTarget):
    """An npm package driven by node/worker.cjs: same workloads and JSON as worker.py.

    Footprint (install, size, dependencies, audit) comes from extras.npm_footprint;
    everything at runtime goes through the shared phases, so the npm SDK is
    interleaved with the Python targets and derived by the same code.
    """

    def __init__(self, spec: dict, work: Path, cfg: dict, node_modules: Path, result: dict | None = None):
        self.spec, self.cfg, self.live, self.tc = spec, cfg, None, None
        self.id = spec["id"]
        self.dir = work / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.node_modules = node_modules
        self.target_env: dict = {}  # env() below is the Node worker's environment, not this
        self.adapter = HERE / "node" / "adapters" / spec["adapter"]
        self.result = result or {"id": self.id, "label": spec["label"], "group": spec.get("group"),
                                 "metrics": {}, "workloads": {}, "notes": [], "errors": []}
        self.result.setdefault("workloads", {})
        self.mock = None
        self.cwd = self.dir / "cwd"
        self.cwd.mkdir(exist_ok=True)

    @property
    def node(self) -> str:
        return shutil.which("node") or "node"

    def env(self) -> dict:
        # NODE_USE_ENV_PROXY makes Node's built-in fetch honour HTTP(S)_PROXY (Node >= 22.21),
        # so outbound attempts reach the mock's sink like they do for Python.
        return env_with({"NODE_PATH": str(self.node_modules), "NODE_USE_ENV_PROXY": "1"},
                        proxy_port=self.mock.port if self.mock else None)

    def worker(self, workload: str, params: dict, timeout: int = 3600, cwd: Path | None = None) -> dict:
        out = self.dir / f"w-{workload}-{time.time_ns()}.json"
        cmd = [self.node, "--expose-gc", HERE / "node" / "worker.cjs", "--adapter", self.adapter,
               "--workload", workload, "--base-url", self.mock.base_url, "--out", out,
               "--log", self.dir / f"log-{workload}.txt"]
        for k, v in params.items():
            cmd += ["--param", f"{k}={v}"]
        # npm targets never run live
        return run_worker(cmd, env=self.env(), timeout=timeout, cwd=cwd or self.cwd, out=out, who="node worker")

    def wants(self, workload: str) -> bool:
        return workload in self.spec.get("workloads", WORKLOAD_ORDER)

    def pyperf_command(self, tools_py: Path, name: str, argv: list) -> dict | None:
        # pyperf --copy-env passes our environment through; set NODE_PATH for it.
        saved = {k: os.environ.get(k) for k in ("NODE_PATH",)}
        os.environ["NODE_PATH"] = str(self.node_modules)
        try:
            return super().pyperf_command(tools_py, name, argv)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def startup(self, tools_py: Path) -> None:
        """#3 require time, #9 cold start, #18 is taken from the import workload."""
        node = self.node
        base = self.pyperf_command(tools_py, "node-startup", [node, "-e", "process.exit(0)"])
        imp = self.pyperf_command(tools_py, "node-require", [node, "-e", f"{self.spec['import_agent']};process.exit(0)"])
        if base and imp:
            self.m("m03_import_time_ms", imp["median"] - base["median"], unit="ms",
                   statement=self.spec["import_agent"], raw=imp, interpreter_startup=base,
                   method="pyperf command of the require a user writes, minus bare node startup")
        cold = self.pyperf_command(tools_py, "cold-start", [node, HERE / "node" / "worker.cjs", "--adapter",
                                                            self.adapter, "--workload", "cold", "--base-url",
                                                            self.mock.base_url, "--out", os.devnull])
        if cold:
            self.m("m09_cold_start_ms", cold["median"], unit="ms", raw=cold,
                   method="pyperf command: node launch to agent ready, no model call",
                   minus_interpreter_ms=(cold["median"] - base["median"]) if base else None)


WORKLOAD_ORDER = ["import", "cold", "first_task", "init", "single", "tool", "multistep", "multiagent",
                  "history", "concurrent", "soak", "tokens"]


# ------------------------------------------------------------ token counting

def make_counter(tools_py: Path):
    """Returns a function counting tokens in a list of request bodies.

    Uses tiktoken o200k_base in the tools venv (approximating the provider's
    chat formatting per the OpenAI cookbook); falls back to chars/4, flagged
    as an estimate.
    """
    script = r'''
import json, sys
bodies = json.load(sys.stdin)
try:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base"); method = "tiktoken o200k_base (cookbook chat formula)"
    count = lambda s: len(enc.encode(s))
except Exception as e:
    method = "estimate: characters / 4 (tiktoken unavailable)"; count = lambda s: (len(s) + 3) // 4
out = []
for b in bodies:
    n = 3
    for m in b.get("messages") or []:
        n += 3
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        n += count(str(m.get("role", ""))) + count(c or "")
        if m.get("tool_calls"):
            n += count(json.dumps(m["tool_calls"]))
        if m.get("name"):
            n += 1 + count(m["name"])
    if b.get("tools"):
        n += count(json.dumps(b["tools"]))
    if b.get("response_format"):
        n += count(json.dumps(b["response_format"]))
    out.append(n)
print(json.dumps({"method": method, "tokens": out}))
'''
    def counter(bodies: list) -> dict:
        r = subprocess.run([str(tools_py), "-c", script], input=json.dumps(bodies), text=True,
                           capture_output=True, timeout=300)
        return json.loads(r.stdout)
    return counter


# ---------------------------------------------------------------- the run

def environment_metadata(tc: Toolchain, profile: str, cfg: dict) -> dict:
    meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "profile": profile, "config": cfg,
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "orchestrator_python": sys.version.split()[0], "benchmark_python": tc.python,
        "uv": shutil.which("uv") is not None, "argv": sys.argv,
    }
    with contextlib.suppress(Exception):
        meta["benchmark_python_version"] = run([tc.python, "-c", "import sys;print(sys.version)"]).stdout.strip()
    with contextlib.suppress(Exception):
        state = git_state(REPO)
        meta["git_sha"], meta["git_dirty"] = state["sha"], state["dirty"]
    with contextlib.suppress(Exception):
        meta["load_avg"] = os.getloadavg()
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    meta["cpu_model"] = line.split(":", 1)[1].strip()
                    break
            meta["mem_total_kb"] = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
            gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            if gov.exists():
                meta["cpu_governor"] = gov.read_text().strip()
    for tool in ("cloc", "docker", "npx", "cargo"):
        meta[f"has_{tool}"] = shutil.which(tool) is not None
    for name, cmd in (("node", ["node", "--version"]), ("npm", ["npm", "--version"]),
                      ("cargo", ["cargo", "--version"]), ("uv", ["uv", "--version"])):
        with contextlib.suppress(Exception):
            meta[f"{name}_version"] = run(cmd).stdout.strip()
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            nt = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
            if nt.exists():
                meta["turbo_disabled"] = nt.read_text().strip() == "1"
    meta["load_avg_start"] = meta.get("load_avg")
    return meta


def environment_warnings(meta: dict) -> list[str]:
    """Conditions that make timing results less trustworthy; shown in the report."""
    w = []
    cores = meta.get("cpu_count") or 1
    for when in ("load_avg_start", "load_avg_end"):
        la = meta.get(when)
        if la and la[0] > 0.5 * cores + 1:
            w.append(f"high system load at {when.split('_')[-1]} ({la[0]:.1f} on {cores} CPUs): another process was busy")
    if meta.get("cpu_governor") not in (None, "performance"):
        w.append(f"CPU governor is '{meta['cpu_governor']}', not 'performance' (frequency scaling adds noise)")
    if meta.get("git_dirty"):
        w.append("the checkout had uncommitted changes, so B is not exactly the recorded commit")
    if meta.get("live"):
        w.append("live model: latency includes the provider and varies run to run")
    return w


def startup_metrics(t: PythonTarget, tools_py: Path, first_round: bool) -> None:
    """#3 import time, #9 cold start (pyperf, fresh processes). Called once per round."""
    base = t.pyperf_command(tools_py, "python-startup", [t.py, "-c", "import os; os._exit(0)"])
    imp_pkg = t.pyperf_command(tools_py, "import-pkg", [t.py, "-c", f"{t.spec['import_pkg']}; import os; os._exit(0)"])
    imp_agent = t.pyperf_command(tools_py, "import-agent", [t.py, "-c", f"{t.spec['import_agent']}; import os; os._exit(0)"])
    if base and imp_agent:
        t.m("m03_import_time_ms", imp_agent["median"] - base["median"], unit="ms",
            statement=t.spec["import_agent"], raw=imp_agent, interpreter_startup=base,
            method="pyperf command of the statement a user writes to get an agent, minus bare interpreter startup")
    if base and imp_pkg:
        t.m("x_import_pkg_ms", imp_pkg["median"] - base["median"], unit="ms", statement=t.spec["import_pkg"],
            raw=imp_pkg, note="bare top-level package import; misleading alone for lazy or namespace packages")
    if t.wants("cold") and "cold" not in getattr_unsupported(t):
        cold = t.pyperf_command(tools_py, "cold-start", [t.py, HERE / "helpers" / "cold.py", t.adapter, t.mock.base_url])
        if cold:
            t.m("m09_cold_start_ms", cold["median"], unit="ms", raw=cold,
                method="pyperf command: process launch to agent ready, no model call",
                minus_interpreter_ms=(cold["median"] - base["median"]) if base else None)
    if not first_round:
        return
    # import-time attribution (one run of -X importtime)
    with contextlib.suppress(Exception):
        r = run([t.py, "-X", "importtime", "-c", t.spec["import_agent"]], env=env_with(getattr(t, "target_env", None)),
                check=False, cwd=t.cwd)
        rows = []
        for line in r.stderr.splitlines():
            if line.startswith("import time:") and "|" in line:
                parts = [p.strip() for p in line[12:].split("|")]
                if parts[0].isdigit():
                    rows.append((int(parts[1]), parts[2]))
        t.result["import_attribution_top"] = [{"cumulative_us": c, "module": m.strip()}
                                              for c, m in sorted(rows, reverse=True)[:20]]


def cmd_run(args) -> Path:
    parent = Path(args.work).expanduser().resolve() if args.work else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="praison-bench-", dir=parent)).resolve()
    try:
        return _run_benchmarks(args, work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


def _run_benchmarks(args, work: Path) -> Path:
    cfg = dict(PROFILES[args.profile])
    for k in ("rounds", "single_n", "soak_n"):
        if getattr(args, k, None):
            cfg[k] = getattr(args, k)
    if args.container:
        cfg["container"] = True
    for k in ("sweep_rounds", "many_levels", "delay_ms", "workloads"):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    if args.repeats:
        cfg.update(dict.fromkeys(("first_task_runs", "many_rounds", "cli_runs", "stock_rounds"), args.repeats))
    cfg = {**scenarios.DEFAULTS, "sweep_rounds": 1, "footprint": True, **cfg}
    selected = set(filter(None, (cfg.get("workloads") or "").split(","))) or set(WORKLOAD_ORDER)
    if selected - set(WORKLOAD_ORDER) - set(scenarios.SCENARIOS):
        sys.exit(f"unknown workloads: {sorted(selected - set(WORKLOAD_ORDER) - set(scenarios.SCENARIOS))}")
    spec = json.loads((HERE / "frameworks.json").read_text())
    wanted = (args.frameworks or cfg["frameworks"])
    names = set(wanted.split(","))
    comp = json.loads((HERE / "competitors.json").read_text())["frameworks"]
    # --checkout LABEL=PATH: every target built from this checkout is also built from that one.
    copies = []
    for item in args.checkout or []:
        label, _, path = item.partition("=")
        path = path.strip()  # empty would mean the current folder, i.e. this checkout under another name
        other = Path(path).expanduser().resolve()
        if not label or not path or not (other / "src" / "praisonai-agents").is_dir():
            sys.exit(f"--checkout needs LABEL=PATH to a PraisonAI checkout, got {item!r}")
        copies += [dict(f, id=f"{f['id']}@{label}", label=f"{f['label']} [{label}]", repo=str(other), copy_of=f["id"])
                   for f in spec["frameworks"] if any("{repo}" in s for s in f["install"])]
    comp_ids = {f["id"] for f in comp}
    # Other frameworks are opt-in: --competitors, or naming one in --frameworks.
    with_comp = args.competitors or bool(names & comp_ids)
    pool = spec["frameworks"] + comp + copies
    for f in comp:
        f.setdefault("group", "comparison")
    if wanted == "all":
        # Opt-in targets (e.g. C, the native fast path) run only when named or by their profile.
        chosen = [f for f in pool if (with_comp or f["id"] not in comp_ids) and not f.get("opt_in")]
    else:
        chosen = [f for f in pool if f["id"] in names or f.get("copy_of") in names or (args.competitors and f["id"] in comp_ids)]
    do_rust = not args.no_rust and not args.live and (
        "praisonai-rust" in names or (wanted == "all" and cfg.get("rust")))
    do_npm = not args.no_npm and not args.live and (
        "praisonai-ts" in names or (wanted == "all" and cfg.get("npm")))
    known = {f["id"] for f in pool} | {"praisonai-rust", "praisonai-ts", "all"}
    if names - known:
        sys.exit(f"unknown framework ids: {sorted(names - known)}")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out or HERE / "results" / f"{stamp}-{args.profile}")
    out_dir.mkdir(parents=True, exist_ok=True)
    wheels = Path(args.wheels).expanduser().resolve() if args.wheels else None
    tc = Toolchain(work, spec.get("python", "3.12"), wheels)
    tools_py = tc.ensure_tools()
    meta = environment_metadata(tc, args.profile, cfg)
    meta["live"] = bool(args.live)
    aa_arg = args.aa if args.aa is not None else (cfg.get("aa") or "")
    aa_ids = [x for x in aa_arg.split(",") if x and x != "none"]
    for aid in aa_ids:
        base_spec = next((f for f in pool if f["id"] == aid), None)
        if base_spec is None:
            sys.exit(f"--aa: unknown framework id {aid}")
        if base_spec not in chosen:
            chosen.append(base_spec)
        # A/A: the same package measured a second time as if it were a different
        # target. Any difference between the two is pure noise; compare uses it
        # as the noise floor for that run.
        chosen.append(dict(base_spec, id=aid + "~aa", label=base_spec["label"] + " (A/A repeat)", aa_of=aid))
    log(f"profile={args.profile} frameworks={[f['id'] for f in chosen]} work={work}")

    targets = [PythonTarget(f, tc, work, cfg, args.live) for f in chosen]
    results_extra: dict = {}
    if "openai-direct" not in [t.id for t in targets]:
        # always needed as the token-overhead and execution-overhead reference
        ref = next(f for f in pool if f["id"] == "openai-direct")
        t = PythonTarget(ref, tc, work, cfg, args.live)
        t.reference_only = True
        targets.append(t)

    # Phase 1: install, footprint, static analysis (sequential; network-bound)
    for t in targets:
        log(f"[{t.id}] install + footprint")
        try:
            if not cfg["footprint"]:
                t.install_only()
                continue
            t.install_and_footprint()
            if cfg["vulns"] and not getattr(t, "reference_only", False) and not t.spec.get("aa_of"):
                vulnerabilities(t, tools_py)
            t.add_measurement_deps()
            if cfg["static"] and not getattr(t, "reference_only", False) and not t.spec.get("aa_of"):
                t.static(tools_py)
        except Exception as e:
            t.err("install", e)
            t.broken = True

    if do_npm:
        from extras import npm_footprint, npm_direct  # noqa: E402
        for ns in spec.get("npm", []):
            log(f"[{ns['id']}] npm install + footprint")
            res, nm = npm_footprint(ns, work, cfg, tools_py, log, REPO)
            if nm is None:
                results_extra[ns["id"]] = res
                continue
            targets.append(NodeTarget(ns, work, cfg, nm, res))
            ref_spec = {"id": ns["id"] + "-direct", "label": "Direct openai npm SDK (reference)",
                        "adapter": "openai_direct.cjs", "import_agent": "require('openai')"}
            dnm = npm_direct(work, nm, log)
            if dnm is not None:
                rt = NodeTarget(ref_spec, work, cfg, dnm)
                rt.reference_only = True
                rt.node_ref_for = ns["id"]
                targets.append(rt)

    live_up = args.live if args.live else None
    tls_dir = None
    if any(scenarios.SCENARIOS.get(w, (None, "custom"))[1] != "custom" for w in selected) and not live_up:
        tls_dir = scenarios.make_certificates(tools_py, work)
    for t in targets:
        if not getattr(t, "broken", False):
            t.mock = Mock(live_up, tls_dir)

    runnable = [t for t in targets if not getattr(t, "broken", False)]
    rounds = cfg["rounds"]
    # Phase 2: startup metrics via pyperf, external timing (interleaved by target)
    # pyperf runs in `startup_rounds` rounds; each round visits every target, so slow
    # drift on the machine (thermal, other load) affects all targets alike.
    startup_rounds = cfg.get("startup_rounds", 1) if "cold" in selected else 0
    log(f"startup metrics (pyperf, {startup_rounds} interleaved rounds)")
    for s_round in range(startup_rounds):
        for t in rotated(runnable, s_round):
            if isinstance(t, NodeTarget):
                if not getattr(t, "reference_only", False):
                    t.startup(tools_py)
                continue
            startup_metrics(t, tools_py, first_round=(s_round == 0))

    # Phase 3: in-process workloads, interleaved: round r runs every target once.
    params = {
        "import": {}, "cold": {}, "first_task": {},
        "init": {"n": 200},
        "single": {"n": cfg["single_n"], "warmup": cfg["warmup"]},
        "tool": {"n": cfg["tool_n"], "warmup": cfg["warmup"]},
        "multistep": {"n": cfg["flow_n"], "warmup": max(2, cfg["warmup"] // 5)},
        "multiagent": {"n": cfg["flow_n"], "warmup": max(2, cfg["warmup"] // 5)},
        "history": {"turns": cfg["history_turns"], "bucket": max(10, cfg["history_turns"] // 5)},
        "concurrent": {"levels": cfg["conc_levels"], "per_slot": cfg["conc_per_slot"], "min_tasks": 100},
        "soak": {"n": cfg["soak_n"], "warmup": 200, "every": max(50, cfg["soak_n"] // 20)},
        "tokens": {},
        **scenarios.params(cfg),
    }
    repeated = {"import": rounds, "init": max(rounds, cfg["first_task_runs"]), "single": rounds, "tool": rounds, "multistep": rounds,
                "multiagent": rounds, "first_task": cfg["first_task_runs"],
                "history": cfg["sweep_rounds"], "concurrent": cfg["sweep_rounds"], **scenarios.repeats(cfg)}
    if args.live:
        # Live: fewer, smaller runs (real tokens cost money); no soak/history/concurrency sweep.
        for k in ("single", "tool", "multistep", "multiagent"):
            params[k] = {"n": args.live_n, "warmup": 1}
        for k in ("soak", "history", "concurrent", *scenarios.SCENARIOS):
            params.pop(k)
    for wl in [w for w in (*WORKLOAD_ORDER, *scenarios.SCENARIOS) if w in params and w in selected and w != "cold"]:
        reps = 1 if args.live else repeated.get(wl, 1)
        log(f"workload {wl} x{reps}")
        for r_i in range(reps):
            for t in rotated(runnable, r_i):
                if wl in scenarios.SCENARIOS:
                    if r_i and t.result["workloads"][wl][0].get("status") == "not_applicable":
                        continue
                    res = scenarios.run_scenario(t, wl, params[wl])
                    t.result["workloads"].setdefault(wl, []).append(res)
                    if res.get("status") == "error":
                        t.err(f"workload {wl}", Exception(res.get("error", "")))
                    continue
                if not t.wants(wl) or (getattr(t, "reference_only", False) and wl not in ("single", "tool", "tokens", "first_task", "concurrent")):
                    continue
                if args.live:
                    t.mock.reset()
                res = t.worker(wl, params[wl])
                if args.live:
                    with contextlib.suppress(Exception):
                        res["live_stats"] = t.mock.stats()
                t.result["workloads"].setdefault(wl, []).append(res)
                if res.get("status") == "error":
                    t.err(f"workload {wl}", Exception(res.get("error", "")))
                if wl == "tokens" and not args.live:
                    # same task, run from a folder holding a typical AGENTS.md
                    # (copied outside this repo: frameworks may also walk up to a git root)
                    proj = t.dir / "project"
                    if not proj.exists():
                        shutil.copytree(HERE / "fixtures" / "project", proj)
                    t.result["workloads"].setdefault("tokens_project_dir", []).append(
                        t.worker("tokens", {}, cwd=proj))
    for t in runnable:
        with contextlib.suppress(Exception):
            t.result["outbound_attempts"] = t.mock.stats().get("outbound", {})
        if args.live:
            t.result["live"] = True

    # CLI startup for targets that declare it
    for t in runnable:
        for argv in t.spec.get("cli", []):
            exe = venv_bin(t.venv, argv[0])
            s = t.pyperf_command(tools_py, "cli-" + "-".join(argv[1:]).strip("-"), [exe, *argv[1:]])
            if s:
                t.m("x_cli_" + "_".join(a.strip("-") for a in argv[1:]) + "_ms", s["median"], unit="ms", raw=s)

    # Phase 4: derive metrics
    ref = next((t for t in targets if t.id == "openai-direct"), None)
    counter = make_counter(tools_py)
    node_refs = {getattr(t, "node_ref_for", None): t for t in runnable if getattr(t, "node_ref_for", None)}
    for t in runnable:
        derive_runtime_metrics(t, node_refs.get(t.id) if isinstance(t, NodeTarget) else ref, counter)
        scenarios.derive(t)

    if cfg["container"] and shutil.which("docker"):
        log("container images")
        base_sizes = docker_base_sizes(work)
        for t in [t for t in targets if not getattr(t, "reference_only", False) and not isinstance(t, NodeTarget)]:
            container_metrics(t, work, base_sizes)

    for t in runnable:
        t.mock.close()

    meta["load_avg_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    meta["warnings"] = environment_warnings(meta)
    is_aa = lambda t: bool(t.spec.get("aa_of"))  # noqa: E731
    results = {"meta": meta,
               "frameworks": {t.id: t.result for t in targets if not getattr(t, "reference_only", False) and not is_aa(t)},
               "reference": {t.id: t.result for t in targets if getattr(t, "reference_only", False)},
               "noise": {t.spec["aa_of"]: t.result for t in targets if is_aa(t)}}
    if do_rust:
        from extras import rust_target  # noqa: E402
        for rs in spec.get("rust", []):
            results["frameworks"][rs["id"]] = rust_target(rs, work, cfg, tools_py, Mock, log, REPO, HERE)
    results["frameworks"].update(results_extra)
    for t in targets:
        if isinstance(t, NodeTarget) and not getattr(t, "reference_only", False):
            for key in ("m17_container_image_bytes",):
                t.result["metrics"].setdefault(key, {"value": None, "status": "n/a: not built for npm yet"})
    path = out_dir / "results.json"
    path.write_text(json.dumps(results, indent=1, default=str))
    from report import render  # noqa: E402
    (out_dir / "REPORT.md").write_text(render(results))
    log(f"done: {path} and {out_dir / 'REPORT.md'}")
    return path


def getattr_unsupported(t: PythonTarget) -> dict:
    if isinstance(t, NodeTarget):
        return {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("ad_probe_" + t.id.replace("-", "_"), t.adapter)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)  # adapters import frameworks lazily, so this is safe
    except Exception:
        return {}
    return getattr(mod, "UNSUPPORTED", {})


def _ok_runs(t: PythonTarget, wl: str) -> list[dict]:
    return [r for r in t.result["workloads"].get(wl, []) if r.get("status") == "ok"]


def _status(t: PythonTarget, wl: str) -> str | None:
    runs = t.result["workloads"].get(wl, [])
    if not runs:
        return None
    if any(r.get("status") == "not_applicable" for r in runs):
        return "n/a: " + runs[0].get("reason", "")
    if not _ok_runs(t, wl):
        return "error: " + runs[0].get("error", "")[:200]
    return None


def derive_runtime_metrics(t: PythonTarget, ref: PythonTarget | None, counter) -> None:
    M = t.m

    def na(key, wl):
        s = _status(t, wl)
        if s:
            M(key, None, status=s)
        return s

    # 18. Module loading count (worker import, median across fresh processes)
    imp = _ok_runs(t, "import")
    if imp:
        M("m18_modules_loaded", int(statistics.median(r["modules_added_by_import"] for r in imp)),
          unit="modules", after="import of the package (sys.modules delta, fresh interpreter)")
    ini = _ok_runs(t, "init")
    if ini:
        M("m05_agent_init_ms", statistics.median(r["cold_init_ms"] for r in ini), unit="ms",
          detail="first agent after import (cold); includes any lazy imports it triggers",
          warm_median_ms=statistics.median(r["warm_init_ms"]["median"] for r in ini),
          modules_added_by_first_init=statistics.median(r["modules_added_by_first_init"] for r in ini))
    else:
        na("m05_agent_init_ms", "init")
    ft = _ok_runs(t, "first_task")
    if ft:
        M("x_first_task_cold_ms", summarize([r["ready_to_done_ms_since_interpreter_start"] for r in ft])["median"],
          unit="ms", detail="interpreter start to first completed task against the mock (catches deferred imports)",
          first_call_only_ms=summarize([r["first_task_ms"] for r in ft]),
          modules_after_first_task=statistics.median(r["modules_total_after_first_task"] for r in ft),
          success=all(r.get("success") for r in ft))
    else:
        na("x_first_task_cold_ms", "first_task")

    # Task workloads: 10, 11, 4, 12, 16
    ref_single = None
    if ref is not None and _ok_runs(ref, "single"):
        ref_single = statistics.median(r["task_ms"]["median"] for r in _ok_runs(ref, "single"))
    ref_tool = None
    if ref is not None and _ok_runs(ref, "tool"):
        ref_tool = statistics.median(r["task_ms"]["median"] for r in _ok_runs(ref, "tool"))
    per = {}
    for wl in ("single", "tool", "multistep", "multiagent"):
        runs = _ok_runs(t, wl)
        if not runs:
            per[wl] = {"status": _status(t, wl) or "not run"}
            continue
        meds = [r["task_ms"]["median"] for r in runs]
        per[wl] = {
            "task_ms_median": statistics.median(meds),
            "task_ms_p95": statistics.median(r["task_ms"]["p95"] for r in runs),
            "between_process_cv_pct": summarize(meds)["cv_pct"],
            "cpu_s_per_task": statistics.median(r["cpu_s_per_task"] for r in runs),
            "cpu_util_pct_of_one_core": statistics.median(r["cpu_util_pct_of_one_core"] for r in runs),
            "requests_per_task": statistics.median(r["requests_per_task"] for r in runs),
            # None when no measured task succeeded (not 0, which would read as an improvement)
            "requests_per_successful_task": statistics.median(
                [r["requests_per_successful_task"] for r in runs if r["requests_per_successful_task"]] or [None]),
            "success_rate": sum(r["success"] for r in runs) / max(1, sum(r["tasks"] for r in runs)),
            "peak_rss_mib": max((r.get("peak_rss_kernel_mib") or 0) for r in runs),
            "peak_rss_sampled_incl_children_mib": max(r["peak_rss_sampled_mib"] for r in runs),
            # same per-round choice as the compare samples: USS, else RSS
            "runtime_memory_mib": statistics.median(
                r["memory_after_warmup"].get("uss_mib", r["memory_after_warmup"].get("rss_mib")) for r in runs),
            # median per field over all rounds
            "memory_after_warmup": {k: statistics.median(r["memory_after_warmup"][k] for r in runs
                                                         if r["memory_after_warmup"].get(k) is not None)
                                    for k in ("uss_mib", "rss_mib", "pss_mib")
                                    if any(r["memory_after_warmup"].get(k) is not None for r in runs)},
            "processes": len(runs),
            "mode": getattr_modes(t).get(wl, "native"),
        }
        if live := [r.get("live_stats") for r in runs if r.get("live_stats")]:
            per[wl]["live_usage"] = live[0].get("usage")
    t.result["tasks"] = per
    if "task_ms_median" in per.get("single", {}):
        s = per["single"]
        M("m10_execution_overhead_ms", s["task_ms_median"] - (ref_single or 0) if ref_single is not None else s["task_ms_median"],
          unit="ms per task", single_task_ms=s["task_ms_median"], direct_sdk_task_ms=ref_single,
          tool_task_ms=per.get("tool", {}).get("task_ms_median"), direct_sdk_tool_task_ms=ref_tool,
          multistep_ms=per.get("multistep", {}).get("task_ms_median"),
          multiagent_ms=per.get("multiagent", {}).get("task_ms_median"),
          method="median task time against the instant mock, minus the direct openai SDK doing the same task")
        M("m11_cpu_seconds_per_task", s["cpu_s_per_task"], unit="CPU s per task",
          utilisation_pct_of_one_core=s["cpu_util_pct_of_one_core"],
          tool=per.get("tool", {}).get("cpu_s_per_task"))
        mem = s["memory_after_warmup"]
        all_uss = all("uss_mib" in r["memory_after_warmup"] for r in _ok_runs(t, "single"))
        M("m04_runtime_memory_mib", s["runtime_memory_mib"], unit="MiB",
          metric="USS" if all_uss else "USS where available, else RSS", rss_mib=mem.get("rss_mib"), pss_mib=mem.get("pss_mib"),
          detail="steady state after warm-up of the single-task workload; includes child processes")
        M("m12_peak_memory_mib", max(max(v.get("peak_rss_mib") or 0, v.get("peak_rss_sampled_incl_children_mib") or 0)
                                     for v in per.values() if isinstance(v, dict)),
          unit="MiB", per_workload={k: v.get("peak_rss_mib") for k, v in per.items()},
          detail="max of the kernel peak RSS and the sampled peak including child processes, "
                 "across single/tool/multistep/multiagent")
        M("m16_api_calls_per_task", s["requests_per_successful_task"], unit="requests per successful task",
          expected={"single": 1, "tool": 2, "multistep": 3, "multiagent": 3},
          observed={k: v.get("requests_per_successful_task") for k, v in per.items()},
          success_rate={k: v.get("success_rate") for k, v in per.items()},
          retries="the mock never fails, so retries are 0 by construction; the live suite records them")
    else:
        for k in ("m10_execution_overhead_ms", "m11_cpu_seconds_per_task", "m04_runtime_memory_mib",
                  "m12_peak_memory_mib", "m16_api_calls_per_task"):
            M(k, None, status=per.get("single", {}).get("status"))
    if per.get("tool", {}).get("requests_per_successful_task") is not None:
        M("x_api_calls_per_tool_task", per["tool"]["requests_per_successful_task"],
          unit="requests per successful tool task", expected=2)

    # 13. Memory growth
    soak = _ok_runs(t, "soak")
    if soak:
        r = soak[0]
        M("m13_memory_growth_mib_per_1000", r.get("uss_mib_per_1000_tasks") if r.get("uss_mib_per_1000_tasks") is not None else r.get("rss_mib_per_1000_tasks"),
          unit="MiB per 1,000 tasks", rss_slope=r.get("rss_mib_per_1000_tasks"), uss_slope=r.get("uss_mib_per_1000_tasks"),
          tasks=r.get("tasks"), samples=r.get("samples"), method="least-squares slope after warm-up, gc.collect() before each sample")
    else:
        na("m13_memory_growth_mib_per_1000", "soak")

    # 14. Concurrent throughput
    conc = _ok_runs(t, "concurrent")
    if conc:
        lv = []  # each level: medians over the runs (one run unless --sweep-rounds), failures summed
        for i, first in enumerate(conc[0]["levels"]):
            ls = [r["levels"][i] for r in conc]
            med = lambda f: statistics.median(f(x) for x in ls)  # noqa: E731,B023
            lv.append({"concurrency": first["concurrency"], "tasks_per_s": med(lambda x: x["tasks_per_s"]),
                       "failures": sum(x["failures"] for x in ls),
                       "latency_ms": {"p95": med(lambda x: x["latency_ms"].get("p95", 0))},
                       "cpu_util_pct_of_one_core": med(lambda x: x["cpu_util_pct_of_one_core"])})
        M("m14_throughput_tasks_per_s", {str(l["concurrency"]): round(l["tasks_per_s"], 1) for l in lv},
          unit="tasks/s by concurrency", mode=conc[0]["mode"],
          failures={str(l["concurrency"]): l["failures"] for l in lv},
          p95_latency_ms={str(l["concurrency"]): round(l["latency_ms"].get("p95", 0), 2) for l in lv},
          cpu_util_pct_of_one_core={str(l["concurrency"]): round(l["cpu_util_pct_of_one_core"], 1) for l in lv})
    else:
        na("m14_throughput_tasks_per_s", "concurrent")

    # History growth (added)
    hist = _ok_runs(t, "history")
    if hist:
        M("x_overhead_vs_history", [(b["history_messages_at_start"],
                                      round(statistics.median(h["buckets"][i]["median_ms"] for h in hist), 2))
                                     for i, b in enumerate(hist[0]["buckets"])],
          unit="(history messages, median ms per turn)")
    else:
        na("x_overhead_vs_history", "history")

    # 15. Token overhead vs the direct SDK reference
    tok = _ok_runs(t, "tokens")
    rtok = _ok_runs(ref, "tokens") if ref is not None else []
    if tok and rtok:
        out = {}
        for kind in ("single", "tool"):
            mine = counter(tok[0][kind]["requests"])
            base = counter(rtok[0][kind]["requests"])
            out[kind] = {"framework_input_tokens": sum(mine["tokens"]), "direct_input_tokens": sum(base["tokens"]),
                         "overhead_tokens": sum(mine["tokens"]) - sum(base["tokens"]),
                         "requests": len(mine["tokens"]), "method": mine["method"]}
        M("m15_token_overhead_tokens", out["single"]["overhead_tokens"], unit="input tokens per task vs direct SDK",
          detail=out, output_tokens="fixed by the mock; measured only in the live suite")
        M("x_token_overhead_tool_tokens", out["tool"]["overhead_tokens"], unit="input tokens per tool task vs direct SDK",
          method=out["tool"]["method"])
        t.result["captured_first_request"] = tok[0]["single"]["requests"][:1]
        proj = _ok_runs(t, "tokens_project_dir")
        if proj:
            mine = counter(proj[0]["single"]["requests"])
            M("x_token_overhead_in_project_dir", sum(mine["tokens"]) - out["single"]["direct_input_tokens"],
              unit="input tokens per task vs direct SDK", method=mine["method"],
              detail="same single task, run from a folder containing a 1 KB AGENTS.md "
                     "(src/praisonai/benchmarks/suite/fixtures/project); shows project files a framework loads on its own")
    else:
        na("m15_token_overhead_tokens", "tokens")


def getattr_modes(t: PythonTarget) -> dict:
    if isinstance(t, NodeTarget):
        return {}
    import importlib.util
    spec = importlib.util.spec_from_file_location("ad_modes_" + t.id.replace("-", "_"), t.adapter)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.suppress(Exception):
        spec.loader.exec_module(mod)
    return getattr(mod, "MODES", {})


# ---------------------------------------------------------- vulnerabilities

OSV_CACHE: dict = {}


def osv_severity(vid: str) -> str:
    if vid in OSV_CACHE:
        return OSV_CACHE[vid]
    sev = "UNKNOWN"
    try:
        with urllib.request.urlopen(f"https://api.osv.dev/v1/vulns/{vid}", timeout=30) as r:
            d = json.load(r)
        ds = (d.get("database_specific") or {}).get("severity")
        if ds:
            sev = ds.upper()
        else:
            for s in d.get("severity") or []:
                if s.get("type", "").startswith("CVSS"):
                    sev = cvss_bucket(s.get("score", ""))
                    break
            if sev == "UNKNOWN":
                for alias in d.get("aliases") or []:
                    if alias.startswith("GHSA-") and alias != vid:
                        sev = osv_severity(alias)
                        break
    except Exception:
        pass
    OSV_CACHE[vid] = sev
    return sev


def cvss_bucket(vector: str) -> str:
    """Rough CVSS v3 base-score bucket from the impact metrics in the vector."""
    try:
        parts = dict(p.split(":") for p in vector.split("/")[1:])
        impact = sum({"H": 2, "L": 1, "N": 0}.get(parts.get(k, "N"), 0) for k in ("C", "I", "A"))
        net = parts.get("AV") == "N"
        if impact >= 5 and net:
            return "CRITICAL"
        if impact >= 4 or (impact >= 2 and net):
            return "HIGH"
        return "MODERATE" if impact >= 1 else "LOW"
    except Exception:
        return "UNKNOWN"


def vulnerabilities(t: PythonTarget, tools_py: Path) -> None:
    freeze = t.dir / "freeze.txt"
    r = run([tools_py, "-m", "pip_audit", "-r", freeze, "--no-deps", "--disable-pip", "-f", "json",
             "--progress-spinner", "off"], check=False, timeout=1800)
    try:
        data = json.loads(r.stdout)
    except Exception:
        t.err("pip-audit", Exception(_redact_proxy_credentials(r.stderr or "")[-500:]))
        return
    findings, by_sev = [], {}
    for dep in data.get("dependencies", []):
        for v in dep.get("vulns", []):
            sev = osv_severity(v["id"])
            by_sev[sev] = by_sev.get(sev, 0) + 1
            findings.append({"package": dep["name"], "version": dep["version"], "id": v["id"],
                             "fix_versions": v.get("fix_versions"), "severity": sev})
    # A local checkout is not on PyPI, so pip-audit skips it: only its dependencies are audited.
    skipped = [d["name"] for d in data.get("dependencies", []) if d.get("skip_reason")]
    t.m("m19_dependency_vulnerabilities", len(findings), by_severity=by_sev, findings=findings,
        skipped=skipped, note_local=bool(skipped),
        tool="pip-audit (PyPI/OSV advisories), severity from OSV")


# ---------------------------------------------------------------- containers

DOCKER_BASE = "python:3.12-slim"
DOCKER_PROXY_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "FTP_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy", "ftp_proxy",
)


def _docker_proxy_build_args(env: dict[str, str] | None = None) -> list[str]:
    """Forward set host proxy variables to ``docker build`` by name only.

    Docker/BuildKit resolves bare ``--build-arg NAME`` from the client environment
    and treats these predefined proxy args specially (excluded from image history
    and final container ENV), so credentials never enter argv or image layers.
    """
    src = os.environ if env is None else env
    args: list[str] = []
    for name in DOCKER_PROXY_VARS:
        if (src.get(name) or "").strip():
            args.extend(["--build-arg", name])
    return args


def _image_sizes(tag: str) -> tuple[int, int]:
    local = int(run(["docker", "image", "inspect", "-f", "{{.Size}}", tag]).stdout.strip())
    p = subprocess.Popen(["docker", "save", tag], stdout=subprocess.PIPE)
    counter = _Counter()  # GzipFile.close() drops its fileobj, so keep our own reference
    comp = gzip.GzipFile(fileobj=counter, mode="wb", compresslevel=6)
    while chunk := p.stdout.read(1 << 20):
        comp.write(chunk)
    comp.close()
    p.wait()
    return local, counter.n


class _Counter:
    def __init__(self):
        self.n = 0

    def write(self, b):
        self.n += len(b)

    def flush(self):
        pass


def docker_base_sizes(work: Path) -> tuple[int, int]:
    run(["docker", "pull", "-q", DOCKER_BASE], timeout=1800)
    return _image_sizes(DOCKER_BASE)


def container_metrics(t: PythonTarget, work: Path, base: tuple[int, int]) -> None:
    ctx = t.dir / "docker"
    shutil.rmtree(ctx, ignore_errors=True)
    ctx.mkdir()
    specs = []
    for s in t.install:
        p = Path(s)
        if p.is_dir():
            shutil.copytree(p, ctx / p.name, ignore=shutil.ignore_patterns(".git", "__pycache__", "tests"))
            specs.append(f"./{p.name}")
        elif p.is_file():  # e.g. B's checkout, already built into a wheel
            shutil.copy2(p, ctx / p.name)
            specs.append(f"./{p.name}")
        else:
            specs.append(s)
    (ctx / "Dockerfile").write_text(
        f"FROM {DOCKER_BASE}\nWORKDIR /src\nCOPY . /src\n"
        f"RUN pip install --no-cache-dir --disable-pip-version-check {' '.join(repr(s) for s in specs)} \\\n"
        f" && rm -rf /src\n")
    tag = f"praison-bench/{t.id.lower()}:latest"
    try:
        run(["docker", "build", "-q", *_docker_proxy_build_args(), "-t", tag, ctx], timeout=3600)
        local, comp = _image_sizes(tag)
        t.m("m17_container_image_bytes", local - base[0], unit="bytes over base image",
            compressed_over_base=comp - base[1], image_local_bytes=local, image_compressed_bytes=comp,
            base_image=DOCKER_BASE, base_local_bytes=base[0], base_compressed_bytes=base[1])
    except Exception as e:
        t.err("container", e)
    finally:
        run(["docker", "image", "rm", "-f", tag], check=False)


# ------------------------------------------------------------------ CLI

def cmd_report(args) -> None:
    from report import render
    res = json.loads(Path(args.results).read_text())
    out = Path(args.out) if args.out else Path(args.results).with_name("REPORT.md")
    out.write_text(render(res))
    print(out)


def cmd_compare(args) -> int:
    from report import compare
    old = json.loads(Path(args.old).read_text())
    new = json.loads(Path(args.new).read_text())
    if args.new == args.old:
        new = old  # one run: A vs B (and its A/A noise floor) inside the same results
    text, flagged = compare(old, new, args.threshold, args.baseline_id, args.candidate_id, args.min_effect)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 1 if (flagged and args.fail) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the suite")
    r.add_argument("--profile", choices=sorted(PROFILES), default="standard")
    r.add_argument("--frameworks", help="comma-separated ids from frameworks.json / competitors.json, or 'all'")
    r.add_argument("--competitors", action="store_true",
                   help="also measure the other frameworks in competitors.json (off by default)")
    r.add_argument("--out", help="results directory (default results/<timestamp>-<profile>)")
    r.add_argument("--work", help="parent directory for per-run scratch space (default: system temp directory)")
    r.add_argument("--keep", action="store_true", help="keep this run's scratch directory")
    r.add_argument("--rounds", type=int)
    r.add_argument("--repeats", type=int, help="fresh processes per opt-in scenario and first task "
                   "(default: the profile's own number for each)")
    r.add_argument("--single-n", dest="single_n", type=int)
    r.add_argument("--soak-n", dest="soak_n", type=int)
    r.add_argument("--workloads", help="comma-separated: run only these, core or opt-in "
                   f"({', '.join(scenarios.SCENARIOS)}); 'cold' is the pyperf startup phase")
    r.add_argument("--checkout", action="append", metavar="LABEL=PATH", help="also measure another local checkout in "
                   "the same run: each {repo} target is added again as <id>@LABEL (repeatable)")
    r.add_argument("--wheels", metavar="DIR", help="keep wheels built from clean checkouts here, by commit, "
                   "and reuse them in later runs")
    r.add_argument("--sweep-rounds", dest="sweep_rounds", type=int, help="repeats of history and concurrent (default 1)")
    r.add_argument("--many-levels", dest="many_levels", help="agents started at once, e.g. 10,100,500")
    r.add_argument("--delay-ms", dest="delay_ms", type=float, help="mock model time in the many-agent scenarios")
    r.add_argument("--container", action="store_true", help="also build images for #17 (needs docker)")
    r.add_argument("--no-rust", action="store_true")
    r.add_argument("--no-npm", action="store_true")
    r.add_argument("--live", metavar="BASE_URL", help="live suite: relay to a real OpenAI-compatible API "
                   "(uses $OPENAI_API_KEY); e.g. https://api.openai.com/v1")
    r.add_argument("--live-n", dest="live_n", type=int, default=5)
    r.add_argument("--aa", metavar="IDS", help="also measure these framework ids a second time (A/A) to estimate "
                   "run noise; `compare` uses it as the noise floor. The quick profile does this for "
                   "praisonaiagents-A by default; pass --aa none to skip it")
    rp = sub.add_parser("report", help="render REPORT.md from results.json")
    rp.add_argument("results")
    rp.add_argument("--out")
    c = sub.add_parser("compare", help="compare two results.json files")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--threshold", type=float, default=10.0, help="percent; default 10 per the plan")
    c.add_argument("--baseline-id", help="compare this framework id in OLD ...")
    c.add_argument("--candidate-id", help="... against this framework id in NEW (e.g. A vs B in one run)")
    c.add_argument("--out")
    c.add_argument("--fail", action="store_true", help="exit 1 when anything is flagged")
    c.add_argument("--min-effect", dest="min_effect", type=float, default=3.0,
                   help="smallest timing/memory change (percent) worth calling a change; the A/A noise floor "
                        "raises it when present (default 3)")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.live:
            os.environ.setdefault("OPENAI_API_KEY", "")
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("--live needs OPENAI_API_KEY")
            BENCH_ENV.pop("OPENAI_API_KEY", None)
        cmd_run(a)
        return 0
    if a.cmd == "report":
        cmd_report(a)
        return 0
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
