"""Offline checks for the opt-in benchmark scenarios: routes, reply matching, n/a reasons, old results."""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "suite"
sys.path.insert(0, str(SUITE))
try:
    import bench
    import report
    import scenarios
finally:
    sys.path.remove(str(SUITE))


@pytest.fixture
def mock():
    m = bench.Mock()
    yield m
    m.close()


def _post(mock, path, body):
    req = urllib.request.Request(mock.root + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"User-Agent": "test-client"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as r:
        return r.read().decode()


def test_mock_waits_for_a_slow_start_by_the_clock(monkeypatch):
    """The unit suite shortens time.sleep, so counting tries gave the server almost no time."""
    begin, real = time.monotonic(), bench.http_json

    def slow_to_answer(*args, **kwargs):
        if time.monotonic() - begin < 1:
            raise ConnectionRefusedError
        return real(*args, **kwargs)

    monkeypatch.setattr(bench, "http_json", slow_to_answer)
    bench.Mock().close()


def test_mock_echoes_request_markers_and_records_the_route(mock):
    chat = json.loads(_post(mock, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi ID<a1>"}]}))
    assert chat["choices"][0]["message"]["content"] == "Hello world ACK[a1]"
    plain = json.loads(_post(mock, "/v1/responses", {"input": "hi"}))
    assert plain["output"][0]["content"][0]["text"] == "Hello world"  # unchanged without a marker
    mock.reset()
    served = mock.stats()["served"]  # survives a reset
    assert served["endpoints"] == {"http://127.0.0.1/v1/chat/completions": 1, "http://127.0.0.1/v1/responses": 1}
    assert served["clients"] == {"test-client": 2}


def test_mock_responses_endpoint_streams_and_calls_a_tool_once(mock):
    body = {"input": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "name": "f"}]}
    assert json.loads(_post(mock, "/v1/responses", body))["output"][0]["name"] == "f"
    body["input"].append({"type": "function_call_output", "call_id": "call_mock_1", "output": "x"})
    text = _post(mock, "/v1/responses", {**body, "stream": True})
    assert "response.output_text.delta" in text and text.rstrip().splitlines()[-1].startswith('data: {"type": "response.completed"')
    mock.reset(tools=0)
    assert json.loads(_post(mock, "/v1/responses", {**body, "input": "hi"}))["output"][0]["type"] == "message"


ADAPTER = '''
import json, re, urllib.request
BASE_URL = None
SWAP = {swap}
def do_import(): pass
def make_agent(instructions, tools=False): return {{}}
def task(agent, prompt):
    if SWAP: prompt = re.sub(r"ID<(n\\d+)x0>", r"ID<\\1x1>", prompt)
    req = urllib.request.Request(BASE_URL + "/chat/completions", method="POST",
                                 data=json.dumps({{"messages": [{{"role": "user", "content": prompt}}]}}).encode())
    with urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(req) as r:
        return json.load(r)["choices"][0]["message"]["content"]
'''


def _worker(tmp_path, mock, workload, swap=False, adapter=None, **params):
    (tmp_path / "ad.py").write_text(adapter or ADAPTER.format(swap=swap))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(SUITE / "worker.py"), "--adapter", str(tmp_path / "ad.py"), "--workload", workload,
                    "--base-url", mock.base_url, "--out", str(out),
                    *[x for k, v in params.items() for x in ("--param", f"{k}={v}")]], check=True, timeout=120)
    return json.loads(out.read_text())


def test_many_agents_report_wall_time_against_ideal(tmp_path, mock):
    mock.reset(delay_ms=100)
    level = _worker(tmp_path, mock, "many_threads", levels="5", delay_ms=100)["levels"][0]
    assert (level["agents"], level["ideal_ms"], level["wrong_replies"], level["errors"]) == (5, 100, 0, 0)
    assert level["wall_ms"] >= 100 and level["requests"] == 5 and level["peak_inflight"] > 1


def test_a_reply_that_belongs_to_another_request_is_counted_as_wrong(tmp_path, mock):
    assert _worker(tmp_path, mock, "many_threads", swap=True, levels="5", delay_ms=0)["levels"][0]["wrong_replies"] == 1


def test_a_workload_the_adapter_cannot_do_is_na_with_a_reason(tmp_path, mock):
    res = _worker(tmp_path, mock, "many_parallel", levels="2", delay_ms=0)
    assert res["status"] == "not_applicable" and "parallel" in res["reason"]


@pytest.mark.parametrize("route", ["custom", "https", "stock"])
def test_a_route_sets_nothing_a_framework_routes_by(tmp_path, monkeypatch, route):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:1")
    monkeypatch.setenv("SSL_CERT_FILE", "/machine/ca.pem")
    monkeypatch.setenv("OPENAI_ORG_ID", "org")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere.invalid")
    m = type("M", (), {"tls_dir": tmp_path, "tls_port": 5})()
    env = scenarios.route_env(bench.env_with(proxy_port=9), route, m, tmp_path / "log")
    assert [k for k in env if k.startswith("OPENAI_")] == ["OPENAI_API_KEY"] and "SSL_CERT_FILE" not in env
    assert not {k.upper() for k in env} & set(scenarios.PROXY_VARS)


def test_stock_route_refuses_other_hosts(tmp_path):
    log = tmp_path / "log"
    env = {**bench.env_with(), "PYTHONPATH": str(scenarios.LOCAL_ROUTE), "BENCH_STOCK_PORT": "1", "BENCH_BLOCKED_LOG": str(log)}
    code = ("import socket\nassert socket.getaddrinfo('api.openai.com', 443)[0][4][0] == '127.0.0.1'\n"
            "try: socket.getaddrinfo('example.com', 443)\nexcept socket.gaierror: print('refused')")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert r.stdout.strip() == "refused", r.stderr
    assert log.read_text() == "example.com\n"


def test_core_workloads_keep_their_environment(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(bench, "run_worker", lambda cmd, env, **kw: seen.append((cmd, env)) or {})
    t = bench.PythonTarget({"id": "x", "label": "x", "install": [], "adapter": "ad_praisonai.py"}, None, tmp_path, {}, None)
    t.mock = type("Mock", (), {"port": 1, "base_url": "http://127.0.0.1:1/v1"})()
    t.worker("single", {})
    assert seen[0][1]["HTTPS_PROXY"] == "http://127.0.0.1:1" and "--target-url" not in seen[0][0]


def test_targets_without_a_command_line_are_na():
    t = type("T", (), {"spec": {}, "mock": None})()
    assert "command line" in scenarios.not_applicable(t, "cli_oneshot") or sys.platform == "win32"


META = {"benchmark_python_version": "3.12.3"}


def _results(walls, bad=0):
    m = {"value": {"10": sorted(walls)[len(walls) // 2]}, "samples": {"10": walls}, "ideal_ms": 200.0,
         "bad_replies": {"10": bad}, "served": {"endpoints": {}, "clients": {}, "loaded": []}}
    return {"label": "x", "metrics": {"x_many_async_ms": m}, "workloads": {}}


def test_scenarios_are_compared_per_level_and_reported():
    res = {"meta": META, "frameworks": {"a": _results([200, 201, 202, 203, 204, 205, 206]),
                                      "b": _results([400, 401, 402, 403, 404, 405, 406], bad=2)}}
    text, flagged = report.compare(res, res, 10.0, "a", "b")
    assert flagged and "one event loop @ 10" in text and "wrong or failed replies (10)" in text
    assert "**2 wrong or failed**" in report.render(res)


def test_wrong_replies_are_compared_by_share_when_repeats_differ():
    def res(bad, tasks):
        m = {"value": 1.0, "samples": [1.0], "bad_replies": {"all": bad}, "bad_share": {"all": bad / tasks}}
        return {"label": "x", "metrics": {"x_task_stock_ms": m}, "workloads": {}}
    worse, better = res(1, 5), res(2, 20)
    assert not [r for r in report.health(worse, better) if "wrong" in r[1]]
    assert [r for r in report.health(better, worse) if "wrong" in r[1]]


def test_results_from_before_the_scenarios_still_render_and_compare():
    old = {"label": "x", "metrics": {"m09_cold_start_ms": {"value": 1.0}, "m13_memory_growth_mib_per_1000": {
        "value": 0.1, "samples": [{"tasks": 1}]}}, "workloads": {}}
    res = {"meta": META, "frameworks": {"a": old}}
    assert "opt-in scenarios" not in report.render(res)
    assert "REGRESSED |" not in report.compare(res, res, 10.0)[0]


def test_scenarios_never_run_by_default():
    for name, cfg in bench.PROFILES.items():
        assert name == "scenarios" or not cfg.get("workloads")
    assert not set(scenarios.SCENARIOS) & set(bench.WORKLOAD_ORDER)


def test_each_round_starts_with_another_target():
    assert [bench.rotated([1, 2, 3], r)[0] for r in range(4)] == [1, 2, 3, 1]
    assert bench.rotated([], 2) == []


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the one-shot command needs a pseudo-terminal")


@pytest.fixture
def oneshot(tmp_path, mock):
    """Runs a shell script as if it were a target's one-shot command."""
    def run(script, **kw):
        exe = tmp_path / "venv" / "bin" / "x"
        exe.parent.mkdir(parents=True, exist_ok=True)
        if script:
            exe.write_text("#!/bin/sh\n" + script)
            exe.chmod(0o755)
        t = type("T", (), {"dir": tmp_path, "venv": tmp_path / "venv", "cwd": tmp_path, "mock": mock,
                           "spec": {"oneshot": ["x"]}, "target_env": {"PRAISONAI_NATIVE": "1"},
                           "base_env": lambda self: bench.env_with(self.target_env)})()
        return scenarios.run_oneshot(t, "custom", tmp_path / "log", **kw)
    return run


@posix_only
def test_exit_time_is_the_commands_own_even_when_a_child_keeps_the_terminal_open(oneshot):
    res = oneshot("echo Hello world\nsleep 3 &\nsleep 0.6\nexit 0\n")
    assert res["status"] == "ok" and res["answer_ms"] < 600 <= res["exit_ms"] < 950, res


@posix_only
def test_a_developers_own_settings_do_not_reach_the_command(oneshot, monkeypatch, tmp_path):
    for k in ("PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT", "PRAISONAI_HOME", "PRAISONAI_NATIVE"):
        monkeypatch.setenv(k, "mine")
    oneshot("env | grep ^PRAISONAI_ > seen\necho Hello world\n")
    assert (tmp_path / "seen").read_text().split() == ["PRAISONAI_NATIVE=1"]


@posix_only
def test_a_command_that_hangs_is_stopped_with_its_children(oneshot, tmp_path):
    res = oneshot("sleep 60 &\necho $! > child\nwait\n", timeout=1)
    assert "no exit within" in res["error"]
    child = (tmp_path / "child").read_text().strip()
    for _ in range(50):
        state = subprocess.run(["ps", "-o", "stat=", "-p", child], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return
        time.sleep(0.1)
    pytest.fail(f"child {child} still running")


@posix_only
def test_a_missing_command_is_an_error_result_not_an_abort(oneshot, monkeypatch):
    import os
    import pty
    opened, openpty = [], pty.openpty
    monkeypatch.setattr(pty, "openpty", lambda: opened.append(openpty()) or opened[-1])
    assert "FileNotFoundError" in oneshot(None)["error"]
    for fd in opened[0]:
        with pytest.raises(OSError):
            os.fstat(fd)  # both ends of the terminal are closed


@posix_only
def test_no_free_terminal_is_an_error_result_not_an_abort(oneshot, monkeypatch):
    import pty

    def none_left():
        raise OSError("out of pty devices")
    monkeypatch.setattr(pty, "openpty", none_left)
    assert "out of pty devices" in oneshot("exit 0\n")["error"]


TOOL_ADAPTER = '''
import json, urllib.request
BASE_URL = None
TOOL_RUNS = {runs}
ASYNC_TOOLS = True
def get_weather(city): return f"Sunny, 21 C in {{city}}"
def do_import(): pass
def make_agent(instructions, tools=False): return tools and TOOL_RUNS
def _post(body):
    req = urllib.request.Request(BASE_URL + "/chat/completions", method="POST", data=json.dumps(body).encode())
    with urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(req) as r:
        return json.load(r)["choices"][0]["message"]
def task(agent, prompt):
    messages = [{{"role": "user", "content": prompt}}]
    if agent is False: return _post({{"messages": messages}})["content"]  # drops its tools
    call = _post({{"messages": messages, "tools": [{{"function": {{"name": "get_weather"}}}}]}})["tool_calls"][0]
    city = json.loads(call["function"]["arguments"])["city"]
    results = [get_weather(city)] * agent or ["Error: no such tool"]
    messages += [{{"role": "tool", "tool_call_id": call["id"], "content": r}} for r in results]
    return _post({{"messages": messages}})["content"]
async def atask(agent, prompt): return task(agent, prompt)
'''


@pytest.mark.parametrize("runs, good", [("1", True), ("False", False), ("0", False), ("2", False)],
                         ids=["once", "tools dropped", "tool failed", "twice"])
def test_a_tool_that_did_not_run_exactly_once_is_a_wrong_task(tmp_path, mock, runs, good):
    adapter = TOOL_ADAPTER.format(runs=runs)
    first = _worker(tmp_path, mock, "first_tool", adapter=adapter)
    assert first["status"] == "ok" and first["success"] is good, first
    level = _worker(tmp_path, mock, "many_tools", adapter=adapter, levels="3", delay_ms=0, tool_ms=0)["levels"][0]
    assert (level["errors"], level["wrong_replies"]) == (0, 0 if good else 3), level


@pytest.mark.parametrize("item", ["pr", "pr=", "pr= ", "=."])
def test_a_checkout_needs_a_name_and_a_path(tmp_path, monkeypatch, item):
    monkeypatch.chdir(SUITE.parents[3])  # here an empty path would resolve to this checkout
    monkeypatch.setattr(bench, "Toolchain", lambda *a: pytest.fail("the checkout was accepted"))
    args = bench.argparse.Namespace(profile="scenarios", container=False, repeats=None, frameworks=None, checkout=[item],
                                    competitors=False, no_rust=True, no_npm=True, live=None, out=str(tmp_path), wheels=None)
    with pytest.raises(SystemExit, match="LABEL=PATH"):
        bench._run_benchmarks(args, tmp_path)


@pytest.mark.parametrize("wl", ["first_task_https", "first_task_stock", "single_stock", "cli_oneshot_stock"])
def test_macos_has_no_scenarios_that_need_the_test_certificate(tmp_path, monkeypatch, wl):
    t = type("T", (), {"spec": {"oneshot": ["x"]}, "mock": type("M", (), {"tls_dir": tmp_path})()})()
    monkeypatch.setattr(scenarios.sys, "platform", "linux")
    monkeypatch.setattr(scenarios.os, "name", "posix")
    assert scenarios.not_applicable(t, wl) is None
    monkeypatch.setattr(scenarios.sys, "platform", "darwin")
    assert "macOS" in scenarios.not_applicable(t, wl)
    assert scenarios.not_applicable(t, "many_async") is None and scenarios.not_applicable(t, "cli_oneshot") is None


@pytest.mark.parametrize("key", sorted(report.PER_LEVEL))
def test_a_level_measured_on_one_side_only_is_reported(key):
    fw = lambda *levels: {"label": "x", "workloads": {}, "metrics": {key: {"value": dict.fromkeys(levels, 5.0)}}}  # noqa: E731
    res = {"meta": META, "frameworks": {"both": fw("10", "500"), "one": fw("10")}}
    text, flagged = report.compare(res, res, 10.0, "both", "one")
    assert flagged and "@ 500: no longer measured" in text
    text, flagged = report.compare(res, res, 10.0, "one", "both")
    assert not flagged and any("@ 500 | not measured" in x and "not compared" in x for x in text.splitlines())


def test_failed_runs_are_compared_by_share():
    run, bad = {"status": "ok", "ready_to_done_ms_since_interpreter_start": 5}, {"status": "error", "error": "boom"}
    few, many = _first_task([run] * 1 + [bad] * 2), _first_task([run] * 17 + [bad] * 3)
    res = {"meta": META, "frameworks": {"few": few, "many": many}}
    text, _ = report.compare(res, res, 10.0, "many", "few")
    assert "failed runs | 3 of 20 | 2 of 3 |" in text
    assert "failed runs |" not in report.compare(res, res, 10.0, "few", "many")[0]


def test_runs_with_another_model_time_are_not_directly_comparable():
    a, b = ({"meta": META, "frameworks": {"x": _results([200] * 7)}} for _ in range(2))
    assert report.comparability(a, b) == []
    b["frameworks"]["x"]["metrics"]["x_many_async_ms"]["ideal_ms"] = 500.0
    assert "200 ms vs 500 ms" in report.comparability(a, b)[0]


def _first_task(runs):
    t = type("T", (), {"result": {"label": "x", "metrics": {}, "workloads": {"first_task_stock": runs}}})()
    t.m = lambda key, value, **kw: t.result["metrics"].__setitem__(key, {"value": value, **kw})
    scenarios.derive(t)
    return t.result


def test_a_fast_time_from_failed_tasks_or_too_few_runs_is_marked():
    run = lambda ms, success=True: {"status": "ok", "ready_to_done_ms_since_interpreter_start": ms, "success": success}  # noqa: E731
    good, wrong = _first_task([run(500)] * 5), _first_task([run(5, False)] * 5)
    partly = _first_task([run(500)] * 2 + [{"status": "error", "error": "boom"}] * 3)
    res = {"meta": META, "frameworks": {"good": good, "wrong": wrong, "partly": partly}}
    row = next(line for line in report.render(res).splitlines() if "only OPENAI_API_KEY set" in line)
    assert "**5 wrong or failed**" in row and "**3 failed runs left out**" in row and row.count("**") == 4
    text, flagged = report.compare(res, res, 10.0, "good", "partly")
    assert flagged and "only OPENAI_API_KEY set: failed runs" in text
