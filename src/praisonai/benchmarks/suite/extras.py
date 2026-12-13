"""Non-Python targets: the PraisonAI Rust SDK (via a harness binary) and the npm package.

Both report into the same metric keys as the Python targets where the metric
means the same thing, and mark the rest not applicable with a reason.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path


def _run(cmd, timeout=3600, env=None, cwd=None, check=True):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=env,
                       cwd=cwd, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed: {r.stderr[-2000:]}")
    return r


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def _pyperf(tools_py, name, argv, flags, work: Path, env=None):
    out = work / f"pyperf-{name}.json"
    out.unlink(missing_ok=True)
    try:
        _run([tools_py, "-m", "pyperf", "command", *flags.split(), "--copy-env", "-q", "--name", name, "-o", out, *argv],
             env=env)
        data = json.loads(out.read_text())
        vals = sorted(v * 1e3 for r in data["benchmarks"][0]["runs"] for v in r.get("values", []))
        return {"median": statistics.median(vals), "n": len(vals), "min": vals[0], "max": vals[-1]}
    except Exception as e:
        return {"error": str(e)[:300]}


NA = lambda reason: {"value": None, "status": f"n/a: {reason}"}  # noqa: E731


def rust_target(spec, work: Path, cfg, tools_py, Mock, log, REPO: Path, HERE: Path) -> dict:
    res = {"id": spec["id"], "label": spec["label"], "group": "praisonai", "metrics": {}, "workloads": {},
           "errors": [], "notes": []}
    M = res["metrics"]
    if not shutil.which("cargo"):
        res["errors"].append({"where": "rust", "error": "cargo not found"})
        return res
    log(f"[{spec['id']}] cargo build --release")
    crate = Path(spec["crate"].replace("{repo}", str(REPO)))
    harness = HERE / spec["harness"]
    target = work / "rust-target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    t = time.perf_counter()
    try:
        _run(["cargo", "build", "--release", "--manifest-path", harness / "Cargo.toml"], env=env, timeout=7200)
    except Exception as e:
        res["errors"].append({"where": "cargo build", "error": str(e)})
        return res
    M["m07_install_time_uncached_s"] = {"value": time.perf_counter() - t, "unit": "s",
                                        "note": "cargo build --release from a clean target dir (Rust has no pip install; "
                                                "this is the build-from-source cost, not an end-user install)"}
    exe = target / "release" / ("praisonai_harness.exe" if os.name == "nt" else "praisonai_harness")
    # Footprint: the SDK's own CLI binary is what a user installs.
    cli_target = work / "rust-cli-target"
    try:
        _run(["cargo", "build", "--release", "-p", "praisonai-cli", "--manifest-path", crate / "Cargo.toml"],
             env=dict(os.environ, CARGO_TARGET_DIR=str(cli_target)), timeout=7200)
        cli = cli_target / "release" / ("praisonai-rust.exe" if os.name == "nt" else "praisonai-rust")
        M["m02_install_size_bytes"] = {"value": cli.stat().st_size, "unit": "bytes",
                                       "note": "release binary of praisonai-cli (not stripped)"}
        if shutil.which("ldd"):
            libs = [l.split()[0] for l in _run(["ldd", cli], check=False).stdout.splitlines() if "=>" in l]
            res["dynamic_libraries"] = libs
    except Exception as e:
        res["errors"].append({"where": "cli build", "error": str(e)[:500]})
    try:
        meta = json.loads(_run(["cargo", "metadata", "--format-version", "1", "--manifest-path",
                                crate / "praisonai" / "Cargo.toml"]).stdout)
        pkg = next(p for p in meta["packages"] if p["name"] == "praisonai")
        direct = sorted({d["name"] for d in pkg["dependencies"] if d.get("kind") is None and not d.get("optional")})
        tree = _run(["cargo", "tree", "-p", "praisonai", "-e", "normal", "--prefix", "none", "--manifest-path",
                     crate / "Cargo.toml"]).stdout
        crates = {l.split()[0] for l in tree.splitlines() if l.strip()} - {"praisonai", "praisonai-derive"}
        M["m01_mandatory_dependencies"] = {"value": len(direct), "names": direct, "unit": "crates"}
        M["m08_transitive_dependencies"] = {"value": len(crates - set(direct)), "unit": "crates"}
    except Exception as e:
        res["errors"].append({"where": "cargo metadata", "error": str(e)[:500]})
    M["m06_wheel_download_bytes"] = NA("no published wheel or package yet")
    M["m03_import_time_ms"] = NA("compiled binary: no import step")
    M["m18_modules_loaded"] = NA("compiled binary: no module loading")
    M["m15_token_overhead_tokens"] = NA("not yet captured for Rust")
    mock = Mock()
    try:
        def w(workload, params):
            out = work / f"rust-{workload}.json"
            cmd = [exe, "--workload", workload, "--base-url", mock.base_url, "--out", out]
            for k, v in params.items():
                cmd += ["--param", f"{k}={v}"]
            out.unlink(missing_ok=True)  # never read the previous round's file after a failed round
            try:
                r = _run(cmd, check=False, env=dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1"))
                d = (json.loads(out.read_text()) if out.exists()
                     else {"status": "error", "error": f"exited {r.returncode} without output: {r.stderr[-500:]}"})
            except subprocess.TimeoutExpired as e:
                d = {"status": "error", "error": f"timed out after {e.timeout:.0f} s"}
            except (OSError, ValueError) as e:  # e.g. a crash while writing
                d = {"status": "error", "error": f"unreadable output: {e}"[:500]}
            out.unlink(missing_ok=True)
            res["workloads"].setdefault(workload, []).append(d)
            return d
        cold = _pyperf(tools_py, "rust-cold", [exe, "--workload", "cold", "--base-url", mock.base_url, "--out", os.devnull],
                       cfg["pyperf"], work)
        M["m09_cold_start_ms"] = {"value": cold.get("median"), "unit": "ms", "raw": cold}
        ini = w("init", {"n": 200})
        M["m05_agent_init_ms"] = {"value": ini.get("cold_init_ms"), "unit": "ms",
                                  "warm_median_ms": (ini.get("warm_init_ms") or {}).get("median"),
                                  "rss_mib_after_201_agents": ini.get("rss_mib_after")}
        ft = [w("first_task", {}) for _ in range(cfg["first_task_runs"])]
        vals = [d["ready_to_done_ms_since_interpreter_start"] for d in ft if d.get("status") == "ok"]
        if vals:
            M["x_first_task_cold_ms"] = {"value": statistics.median(vals), "unit": "ms"}
        n = max(2000, cfg["single_n"] * 10)
        singles = [w("single", {"n": n, "warmup": cfg["warmup"]}) for _ in range(cfg["rounds"])]
        ok = [s for s in singles if s.get("status") == "ok"]
        if ok:
            s = ok[0]
            med = statistics.median(x["task_ms"]["median"] for x in ok)
            res["tasks"] = {"single": {"task_ms_median": med, "requests_per_task": s["requests_per_task"],
                                       "success_rate": s["success"] / s["tasks"], "mode": "native"}}
            M["m10_execution_overhead_ms"] = {"value": med, "unit": "ms per task", "single_task_ms": med,
                                              "note": "absolute task time; no direct-SDK reference subtracted"}
            cpus = [x["cpu_s_per_task"] for x in ok if x.get("cpu_s_per_task") is not None]
            if cpus:
                M["m11_cpu_seconds_per_task"] = {"value": statistics.median(cpus), "unit": "CPU s per task",
                                                 "note": "/proc clock ticks (10 ms) over many tasks; Linux only"}
            rss = [x["memory_after_warmup"]["rss_mib"] for x in ok if (x.get("memory_after_warmup") or {}).get("rss_mib")]
            M["m04_runtime_memory_mib"] = {"value": statistics.median(rss) if rss else None, "unit": "MiB",
                                           "metric": "RSS (USS not collected for Rust yet)", "rounds": len(rss)}
            M["m12_peak_memory_mib"] = {"value": max((x.get("peak_rss_kernel_mib") or 0) for x in ok), "unit": "MiB"}
            M["m16_api_calls_per_task"] = {"value": s["requests_per_task"], "unit": "requests per task"}
        hist = w("history", {"turns": cfg["history_turns"], "bucket": max(10, cfg["history_turns"] // 5)})
        if hist.get("buckets"):
            M["x_overhead_vs_history"] = {"value": [(b["history_messages_at_start"], round(b["median_ms"], 3))
                                                    for b in hist["buckets"]],
                                          "note": "Rust keeps a capped history window by default"}
        conc = w("concurrent", {"levels": cfg["conc_levels"], "per_slot": cfg["conc_per_slot"], "min_tasks": 100})
        if conc.get("levels"):
            M["m14_throughput_tasks_per_s"] = {
                "value": {str(l["concurrency"]): round(l["tasks_per_s"], 1) for l in conc["levels"]},
                "unit": "tasks/s by concurrency", "mode": "tokio",
                "failures": {str(l["concurrency"]): l["failures"] for l in conc["levels"]},
                "note": "may be bounded by the single-threaded mock server at high rates"}
        soak = w("soak", {"n": cfg["soak_n"], "warmup": 200, "every": max(50, cfg["soak_n"] // 20)})
        if soak.get("rss_mib_per_1000_tasks") is not None:
            M["m13_memory_growth_mib_per_1000"] = {"value": soak["rss_mib_per_1000_tasks"], "unit": "MiB per 1,000 tasks",
                                                   "metric": "RSS"}
    finally:
        mock.close()
    # Static
    src = crate / "praisonai" / "src"
    if shutil.which("cloc"):
        out = json.loads(_run(["cloc", "--json", "--quiet", src]).stdout)
        M["m20_lines_of_code"] = {"value": out.get("Rust", {}).get("code"), "unit": "lines", "tool": "cloc",
                                  "note": "includes inline #[cfg(test)] modules"}
    if shutil.which("npx"):
        try:
            outd = work / "rust-jscpd"
            _run(["npx", "--yes", "jscpd@5.4.3", "--silent", "--format", "rust", "--min-tokens", "70", "--min-lines", "6",
                  "--reporters", "json", "--output", outd, src], check=False, timeout=1800)
            tot = json.loads((outd / "jscpd-report.json").read_text())["statistics"]["total"]
            M["m21_code_duplication_pct"] = {"value": round(tot["percentage"], 2), "unit": "% of lines"}
        except Exception as e:
            res["errors"].append({"where": "jscpd", "error": str(e)[:300]})
    if shutil.which("cargo-audit"):
        r = _run(["cargo", "audit", "--json", "-f", crate / "Cargo.lock"], check=False)
        with_v = json.loads(r.stdout or "{}").get("vulnerabilities", {})
        M["m19_dependency_vulnerabilities"] = {"value": with_v.get("count"), "tool": "cargo audit"}
    else:
        M["m19_dependency_vulnerabilities"] = NA("cargo-audit not installed")
    M["m17_container_image_bytes"] = NA("not built for Rust yet")
    return res


def npm_footprint(spec, work: Path, cfg, tools_py, log, repo: Path):
    """Install the npm package and take the footprint metrics. Runtime metrics come
    from node/worker.cjs through bench.NodeTarget. Returns (result, node_modules)."""
    res = {"id": spec["id"], "label": spec["label"], "group": "praisonai", "metrics": {}, "workloads": {},
           "errors": [], "notes": []}
    M = res["metrics"]
    npm, node = shutil.which("npm"), shutil.which("node")
    if not npm or not node:
        res["errors"].append({"where": "npm", "error": "node/npm not found"})
        return res, None
    d = work / "npm"
    cache = work / "npm-cache"
    flags = ["--no-audit", "--no-fund", "--silent", "--cache", cache]
    try:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        _run([npm, "init", "-y"], cwd=d)
        shutil.rmtree(cache, ignore_errors=True)
        t = time.perf_counter()
        _run([npm, "install", *flags, spec["package"]], cwd=d, timeout=3600)
        M["m07_install_time_uncached_s"] = {"value": time.perf_counter() - t, "unit": "s", "tool": "npm"}
        shutil.rmtree(d / "node_modules")
        (d / "package-lock.json").unlink(missing_ok=True)
        t = time.perf_counter()
        _run([npm, "install", *flags, "--prefer-offline", spec["package"]], cwd=d, timeout=3600)
        M["m07_install_time_cached_s"] = {"value": time.perf_counter() - t, "unit": "s", "tool": "npm"}
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        res["errors"].append({"where": "npm install", "error": str(exc)[:500]})
        return res, None
    nm = d / "node_modules"
    M["m02_install_size_bytes"] = {"value": _dir_size(nm), "unit": "bytes",
                                   "note": "npm install defaults (optional and peer dependencies included)"}
    pkgs = [p for p in nm.glob("*") if p.is_dir() and not p.name.startswith(".")]
    count = sum(len([q for q in p.iterdir() if q.is_dir()]) if p.name.startswith("@") else 1 for p in pkgs)
    pj = json.loads((nm / spec["require"] / "package.json").read_text())
    direct = sorted((pj.get("dependencies") or {}).keys())
    M["m01_mandatory_dependencies"] = {"value": len(direct), "names": direct,
                                       "optional": len(pj.get("optionalDependencies") or {}),
                                       "peer": len(pj.get("peerDependencies") or {})}
    M["m08_transitive_dependencies"] = {"value": count - 1 - len(direct), "total_installed": count}
    try:
        import urllib.request
        view = json.loads(_run([npm, "view", spec["package"], "dist", "--json"]).stdout)
        # GET and count bytes: registry CDNs often omit Content-Length on HEAD.
        with urllib.request.urlopen(view["tarball"], timeout=60) as r:
            size = 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                size += len(chunk)
        M["m06_wheel_download_bytes"] = {"value": size, "unit": "bytes", "unpacked": view.get("unpackedSize"),
                                         "file_count": view.get("fileCount"), "note": "npm tarball"}
    except Exception as e:
        res["errors"].append({"where": "tarball size", "error": str(e)[:200]})
    try:
        aud = json.loads(_run([npm, "audit", "--json"], cwd=d, check=False).stdout or "{}")
        v = (aud.get("metadata") or {}).get("vulnerabilities") or {}
        M["m19_dependency_vulnerabilities"] = {"value": v.get("total"), "by_severity":
                                               {k: v[k] for k in ("critical", "high", "moderate", "low", "info") if k in v},
                                               "tool": "npm audit"}
    except Exception as e:
        res["errors"].append({"where": "npm audit", "error": str(e)[:200]})
    # 20/21: the published package ships compiled JS (CommonJS and ESM copies), which
    # would double-count; measure the TypeScript source in this checkout instead.
    src = repo / spec.get("source", "src/praisonai-ts/src")
    if src.exists():
        if shutil.which("cloc"):
            with __import__("contextlib").suppress(Exception):
                out = json.loads(_run(["cloc", "--json", "--quiet", "--exclude-dir=__tests__,tests",
                                       "--not-match-f=\\.(test|spec)\\.ts$", src]).stdout)
                M["m20_lines_of_code"] = {"value": out.get("TypeScript", {}).get("code"), "unit": "lines",
                                          "tool": "cloc", "source": "this checkout's src/praisonai-ts/src (TypeScript)"}
        if shutil.which("npx"):
            try:
                outd = work / "ts-jscpd"
                _run(["npx", "--yes", "jscpd@5.4.3", "--silent", "--format", "typescript", "--min-tokens", "70",
                      "--min-lines", "6", "--ignore", "**/*.test.ts,**/*.spec.ts,**/__tests__/**",
                      "--reporters", "json", "--output", outd, src], check=False, timeout=1800)
                tot = json.loads((outd / "jscpd-report.json").read_text())["statistics"]["total"]
                M["m21_code_duplication_pct"] = {"value": round(tot["percentage"], 2), "unit": "% of lines",
                                                 "source": "this checkout's TypeScript source"}
            except Exception as e:
                res["errors"].append({"where": "jscpd", "error": str(e)[:300]})
    return res, nm


def npm_direct(work: Path, nm: Path, log):
    """The raw `openai` npm SDK, at the version the PraisonAI package resolved, as the Node floor."""
    npm = shutil.which("npm")
    try:
        ver = json.loads((nm / "openai" / "package.json").read_text())["version"]
    except Exception:
        ver = "latest"
    d = work / "npm-direct"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    try:
        _run([npm, "init", "-y"], cwd=d)
        _run([npm, "install", "--no-audit", "--no-fund", "--silent", "--cache", work / "npm-cache", f"openai@{ver}"],
             cwd=d, timeout=1800)
        return d / "node_modules"
    except Exception as e:
        log(f"  ! npm direct reference install failed: {str(e)[:200]}")
        return None
