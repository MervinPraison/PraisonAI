"""The full `docker run` command of every path of DockerSandbox, without a Docker daemon."""

import asyncio
import logging
import os
import stat

import pytest

from praisonai_sandbox.docker import DockerSandbox
from praisonaiagents.sandbox import ResourceLimits, SandboxConfig, SandboxStatus
from praisonaiagents.sandbox.config import SecurityPolicy

IMAGE = "python:3.12-slim"
PRIVILEGES = [
    "--cap-drop=ALL", "--cap-add=DAC_OVERRIDE", "--cap-add=FOWNER", "--cap-add=CHOWN",
    "--security-opt", "no-new-privileges",
]

# Every way into a container: (method, arguments, what runs after the image).
PATHS = {
    "execute-python": ("execute", {"code": "print(1)"}, ["python", "{script}"]),
    "execute-bash": ("execute", {"code": "echo hi", "language": "bash"}, ["bash", "{script}"]),
    "execute_file": ("execute_file", {"args": ["a b", "$x"]}, ["python", "{script}", "a b", "$x"]),
    "run_command-str": ("run_command", {"command": "echo 'a b'"}, ["sh", "-c", "echo 'a b'"]),
    "run_command-list": ("run_command", {"command": ["echo", "a b"]}, ["sh", "-c", "echo 'a b'"]),
    "run_command-shell": (
        "run_command", {"command": "echo a | cat", "shell": True}, ["sh", "-c", "echo a | cat"]),
}

# name: (config, limits, what the options must be)
SETTINGS = {
    "default": ({}, ResourceLimits(), {}),
    "read-only": (
        {"security_policy": SecurityPolicy.strict()}, ResourceLimits(), {"read_only": True}),
    "docker-privileges": (
        {"metadata": {"docker_privileges": "default"}}, ResourceLimits(), {"privileges": []}),
    "network-from-limits": (
        {}, ResourceLimits(max_processes=500, network_enabled=True),
        {"pids": ["--pids-limit", "500"], "network": []}),
    "network-from-policy": (
        {"security_policy": SecurityPolicy(allow_network=True)},
        ResourceLimits(network_enabled=True), {"network": []}),
    "policy-refuses-network": (
        {"security_policy": SecurityPolicy(allow_network=False)},
        ResourceLimits(network_enabled=True), {}),
    "policy-alone-gives-no-network": (
        {"security_policy": SecurityPolicy(allow_network=True)}, ResourceLimits(), {}),
    "small": (
        {}, ResourceLimits(max_processes=0, memory_mb=64, cpu_percent=50),
        {"memory": "64m", "cpus": "0.5", "pids": []}),
}


def _sandbox(tmp_path, **config):
    sandbox = DockerSandbox(config=SandboxConfig(sandbox_type="docker", **config))
    sandbox._is_running, sandbox._temp_dir = True, str(tmp_path / "shared")
    (tmp_path / "shared").mkdir()
    return sandbox


def _run(tmp_path, monkeypatch, path, config, limits, env=None, working_dir=None):
    """The argv that *path* starts, and its result."""
    started = []

    class Process:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def start(*argv, **kwargs):
        started.append(list(argv))
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    method, arguments, _ = PATHS[path]
    arguments = dict(arguments, limits=limits, env=env)
    if method == "execute_file":
        script = tmp_path / "script.py"
        script.write_text("print(1)")
        arguments["file_path"] = str(script)
    elif working_dir is not None:
        arguments["working_dir"] = working_dir
    result = asyncio.run(getattr(_sandbox(tmp_path, **config), method)(**arguments))
    (argv,) = started
    return argv, result


def _expected(tmp_path, path, result, *, read_only=False, privileges=PRIVILEGES, memory="512m",
              cpus="1.0", pids=("--pids-limit", "128"), network=("--network", "none"),
              env=(), working_dir=None):
    name = f"praisonai-{result.execution_id}"
    script = f"/sandbox/code_{result.execution_id}.py"
    inner = [word.format(script=script) if word == "{script}" else word for word in PATHS[path][2]]
    mount = f"{tmp_path / 'shared'}:/sandbox"
    mounts = ["-v", f"{mount}:ro", "--read-only"] if read_only else ["-v", mount]
    env_args = [word for pair in env for word in ("-e", pair)]
    limit_args = ["--memory", memory, "--cpus", cpus, *pids, *network, *env_args]
    return ["docker", "run", "--rm", "--name", name, "--label", "praisonai=sandbox-exec",
            *mounts, *privileges, *limit_args, "-w", working_dir or "/sandbox", IMAGE, *inner]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("setting", SETTINGS)
def test_full_command(tmp_path, monkeypatch, path, setting):
    config, limits, options = SETTINGS[setting]
    argv, result = _run(tmp_path, monkeypatch, path, config, limits)
    assert result.status == SandboxStatus.COMPLETED, result.error
    assert argv == _expected(tmp_path, path, result, **options)


@pytest.mark.parametrize("path", PATHS)
def test_environment_of_the_config_and_the_call(tmp_path, monkeypatch, path):
    config = {"env": {"REGION": "eu", "MODE": "config"}}
    argv, result = _run(tmp_path, monkeypatch, path, config, ResourceLimits(),
                        env={"MODE": "call", "TEXT": "a b; c"})
    assert argv == _expected(
        tmp_path, path, result, env=("REGION=eu", "MODE=call", "TEXT=a b; c"))


# execute_file() takes no working folder.
@pytest.mark.parametrize("path", [p for p in PATHS if p != "execute_file"])
@pytest.mark.parametrize("working_dir", [None, "/sandbox", "/w"])
def test_working_folder(tmp_path, monkeypatch, path, working_dir):
    argv, result = _run(tmp_path, monkeypatch, path, {}, ResourceLimits(), working_dir=working_dir)
    assert argv == _expected(tmp_path, path, result, working_dir=working_dir)


# ---- the time limit ----

LIMIT_ERRORS = {"execute": "Execution timed out after 1s", "run_command": "Command timed out after 1s"}


@pytest.fixture
def docker_log(tmp_path, monkeypatch):
    """A `docker` program, first in PATH, that logs its arguments; `run` takes a minute."""
    log = tmp_path / "calls.txt"
    program = tmp_path / "bin" / "docker"
    program.parent.mkdir()
    program.write_text(f'''#!/bin/sh\necho "$@" >> "{log}"\n[ "$1" = run ] && exec sleep 60\nexit 0\n''')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{program.parent}{os.pathsep}{os.environ['PATH']}")
    return lambda: log.read_text().splitlines()


def _run_into_the_limit(tmp_path, method):
    sandbox = _sandbox(tmp_path)
    limits = ResourceLimits(timeout_seconds=1)
    what = "pass" if method == "execute" else ["sleep", "60"]
    return asyncio.run(getattr(sandbox, method)(what, limits=limits))


@pytest.mark.skipif(os.name != "posix", reason="a shell script stands in for docker")
@pytest.mark.parametrize("method", LIMIT_ERRORS)
def test_the_time_limit_kills_the_container(tmp_path, docker_log, method):
    result = _run_into_the_limit(tmp_path, method)
    assert (result.status, result.error) == (SandboxStatus.TIMEOUT, LIMIT_ERRORS[method])
    run, kill = docker_log()
    assert kill == f"kill praisonai-{result.execution_id}"
    assert f"--name praisonai-{result.execution_id} " in run
    assert list((tmp_path / "shared").iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="a shell script stands in for docker")
@pytest.mark.parametrize("method", LIMIT_ERRORS)
def test_a_docker_kill_that_cannot_start(tmp_path, docker_log, monkeypatch, caplog, method):
    real = asyncio.create_subprocess_exec

    async def start(*argv, **kwargs):
        if argv[1] == "kill":
            raise OSError("cannot start")
        return await real(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    with caplog.at_level(logging.WARNING, logger="praisonai_sandbox.docker"):
        result = _run_into_the_limit(tmp_path, method)
    assert (result.status, result.error) == (SandboxStatus.TIMEOUT, LIMIT_ERRORS[method])
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [f"Could not kill container praisonai-{result.execution_id}"]
