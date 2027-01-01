"""Offline checks for benchmark container builds behind an HTTP/HTTPS proxy."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlunsplit

SUITE = Path(__file__).resolve().parents[2] / "benchmarks" / "suite"
ALL_PROXY_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "ftp_proxy",
)


def _load_bench():
    spec = importlib.util.spec_from_file_location("benchmark_container_proxy_bench", SUITE / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    before = set(sys.modules)
    sys.path.insert(0, str(SUITE))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SUITE))
        for extra in set(sys.modules) - before:
            if (getattr(sys.modules[extra], "__file__", None) or "").startswith(str(SUITE)):
                del sys.modules[extra]
    return mod


def _target(bench, tmp_path):
    spec = {"id": "praisonaiagents-A", "label": "A", "install": ["praisonaiagents==1.9.0"], "adapter": "ad_praisonai.py"}
    return bench.PythonTarget(spec, tc=None, work=tmp_path, cfg={}, live=None)


def _clear_proxies(monkeypatch):
    for var in ALL_PROXY_VARS:
        monkeypatch.delenv(var, raising=False)


def _extract_build_args(cmd):
    args = []
    it = iter(cmd)
    for token in it:
        if token == "--build-arg":
            args.append(next(it))
    return args


def _proxy_url(user: str, token: str, host: str = "proxy.corp:8080") -> str:
    return urlunsplit(("http", f"{user}:{token}@{host}", "", "", ""))


def test_container_build_forwards_proxy_build_args_by_name_only(tmp_path, monkeypatch):
    bench = _load_bench()
    _clear_proxies(monkeypatch)
    user = "proxyuser"
    token = "placeholder-val"
    proxy_url = _proxy_url(user, token)
    for var in ALL_PROXY_VARS:
        val = "localhost,127.0.0.1,.corp" if var.lower() == "no_proxy" else proxy_url
        monkeypatch.setenv(var, val)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-env-value")

    cmds = []
    monkeypatch.setattr(bench, "run", lambda cmd, **kw: cmds.append([str(c) for c in cmd]))
    monkeypatch.setattr(bench, "_image_sizes", lambda tag: (250, 120))

    target = _target(bench, tmp_path)
    bench.container_metrics(target, tmp_path, (100, 50))

    assert len(cmds) == 2
    build_cmd, rm_cmd = cmds
    assert build_cmd[:2] == ["docker", "build"]
    assert rm_cmd[:3] == ["docker", "image", "rm"]

    # Every set proxy variable is forwarded by name only (Docker resolves values from env).
    forwarded = _extract_build_args(build_cmd)
    assert set(forwarded) == set(ALL_PROXY_VARS)
    assert all("=" not in arg for arg in forwarded)
    assert "OPENAI_API_KEY" not in forwarded

    # Credentials never appear in argv or in the generated Dockerfile.
    argv_joined = " ".join(build_cmd)
    assert token not in argv_joined
    assert user not in argv_joined
    assert "proxy.corp" not in argv_joined

    dockerfile = (target.dir / "docker" / "Dockerfile").read_text()
    assert token not in dockerfile
    assert "proxy.corp" not in dockerfile
    assert "ENV " not in dockerfile
    assert "ARG " not in dockerfile

    metric = target.result["metrics"]["m17_container_image_bytes"]
    assert metric["value"] == 150
    assert metric["compressed_over_base"] == 70


def test_container_build_omits_unset_and_blank_proxy_vars(tmp_path, monkeypatch):
    bench = _load_bench()
    _clear_proxies(monkeypatch)

    cmds = []
    monkeypatch.setattr(bench, "run", lambda cmd, **kw: cmds.append([str(c) for c in cmd]))
    monkeypatch.setattr(bench, "_image_sizes", lambda tag: (200, 100))

    target = _target(bench, tmp_path / "none")
    bench.container_metrics(target, tmp_path, (100, 50))
    assert _extract_build_args(cmds[0]) == []

    cmds.clear()
    monkeypatch.setenv("HTTP_PROXY", "")
    monkeypatch.setenv("ALL_PROXY", "   ")
    monkeypatch.setenv("https_proxy", "http://proxy.corp:3128")
    monkeypatch.setenv("NO_PROXY", "localhost")

    target2 = _target(bench, tmp_path / "partial")
    bench.container_metrics(target2, tmp_path, (100, 50))
    forwarded = _extract_build_args(cmds[0])
    assert "NO_PROXY" in forwarded and "https_proxy" in forwarded
    assert not ({k.lower() for k in forwarded} & {"http_proxy", "all_proxy", "ftp_proxy"})

    # Explicit case-sensitive mapping check (platform-independent, including Windows).
    assert bench._docker_proxy_build_args({
        "HTTP_PROXY": "",
        "HTTPS_PROXY": "   ",
        "https_proxy": "http://proxy.corp:3128",
        "NO_PROXY": "localhost",
        "OPENAI_API_KEY": "unrelated-env-value",
    }) == ["--build-arg", "NO_PROXY", "--build-arg", "https_proxy"]


def test_container_build_failure_does_not_leak_proxy_credentials(tmp_path, monkeypatch):
    bench = _load_bench()
    _clear_proxies(monkeypatch)
    user = "proxyuser2"
    token = "placeholder-val-2"
    monkeypatch.setenv("HTTPS_PROXY", _proxy_url(user, token))

    def fake_subprocess_run(cmd, **kw):
        if cmd[:2] == ["docker", "build"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="proxy auth failed")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", fake_subprocess_run)

    target = _target(bench, tmp_path)
    bench.container_metrics(target, tmp_path, (100, 50))

    assert len(target.result["errors"]) == 1
    err = target.result["errors"][0]["error"]
    assert "--build-arg HTTPS_PROXY" in err
    assert token not in err
    assert user not in err


def test_run_redacts_proxy_credentials_across_full_stderr_before_slicing(monkeypatch):
    import pytest

    bench = _load_bench()
    _clear_proxies(monkeypatch)
    user = "corpuser"
    token = "s3cr3t-proxy-pass"
    monkeypatch.setenv("HTTPS_PROXY", _proxy_url(user, token, "proxy.corp:8080"))
    monkeypatch.setenv("NO_PROXY", "localhost,internal.corp")

    # Place a credentialed proxy URL straddling the -3000 boundary AND another near the tail.
    url = _proxy_url(user, token, "proxy.corp:8080")
    stderr = ("A" * 500) + url + ("B" * 2990) + f" failed via {url} (NO_PROXY=localhost,internal.corp)"

    monkeypatch.setattr(
        bench.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr),
    )

    with pytest.raises(RuntimeError) as exc_info:
        bench.run(["docker", "build", "."])

    msg = str(exc_info.value)
    assert token not in msg
    assert user not in msg
    assert "[REDACTED]@proxy.corp:8080" in msg
    assert "NO_PROXY=localhost,internal.corp" in msg


def test_run_redacts_credential_split_at_3000_boundary(monkeypatch):
    import pytest

    bench = _load_bench()
    _clear_proxies(monkeypatch)
    user = "splituser"
    token = "split-secret-token"
    url = _proxy_url(user, token, "proxy.corp:8080")
    monkeypatch.setenv("http_proxy", url)

    # Put `http://splituser:` before the -3000 cut so `split-secret-token@proxy.corp:8080`
    # would otherwise survive if slicing happened before redaction.
    tail = "X" * (3000 - len(f"{token}@proxy.corp:8080"))
    stderr = f"prefix {url}{tail}"

    monkeypatch.setattr(
        bench.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr),
    )

    with pytest.raises(RuntimeError) as exc_info:
        bench.run(["docker", "build", "."])

    msg = str(exc_info.value)
    assert token not in msg
    assert user not in msg
    assert "[REDACTED]@proxy.corp:8080" in msg


def test_run_redacts_proxy_passwords_with_special_chars_and_percent_encoding(monkeypatch):
    import pytest

    bench = _load_bench()
    _clear_proxies(monkeypatch)
    # Unencoded '#', '?', '/', and '@' in proxy password break naive urlsplit().
    monkeypatch.setenv("HTTPS_PROXY", "http://alice:p#ss?q/r@proxy.corp:8080")
    monkeypatch.setenv("HTTP_PROXY", "http://bob:sec@ret@proxy2.corp:3128")
    monkeypatch.setenv("NO_PROXY", "localhost,.internal.corp")

    stderr = (
        "connect failed http://alice:p#ss?q/r@proxy.corp:8080 "
        "and encoded http://bob:sec%40ret@proxy2.corp:3128 "
        "and pip.conf socks5h://carol:from-config-pass@socks.corp:1080 "
        "NO_PROXY=localhost,.internal.corp"
    )
    monkeypatch.setattr(
        bench.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr),
    )

    with pytest.raises(RuntimeError) as exc_info:
        bench.run(["docker", "build", "."])

    msg = str(exc_info.value)
    for leaked in ("p#ss", "q/r", "sec%40ret", "sec@ret", "from-config-pass", "alice", "bob", "carol"):
        assert leaked not in msg
    assert "http://[REDACTED]@proxy.corp:8080" in msg
    assert "http://[REDACTED]@proxy2.corp:3128" in msg
    assert "socks5h://[REDACTED]@socks.corp:1080" in msg
    assert "NO_PROXY=localhost,.internal.corp" in msg


def test_vulnerabilities_redacts_pip_audit_stderr_before_slicing(tmp_path, monkeypatch):
    bench = _load_bench()
    _clear_proxies(monkeypatch)
    secret = "audit-proxy-pass#1?2/3"
    url = f"http://audituser:{secret}@proxy.corp:8080"
    monkeypatch.setenv("HTTPS_PROXY", url)

    # Put credential straddling the -500 boundary so slicing before redacting would leak it.
    tail = "Z" * (500 - len(f"{secret}@proxy.corp:8080"))
    raw_stderr = f"pip-audit error via {url}{tail}"

    monkeypatch.setattr(
        bench,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="not-json", stderr=raw_stderr),
    )

    target = _target(bench, tmp_path)
    bench.vulnerabilities(target, Path("/usr/bin/python3"))

    assert len(target.result["errors"]) == 1
    err = target.result["errors"][0]["error"]
    assert secret not in err
    assert "audituser" not in err
    assert "[REDACTED]@proxy.corp:8080" in err
