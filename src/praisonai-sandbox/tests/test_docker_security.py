"""
Unit tests for DockerSandbox SecurityPolicy enforcement.

These tests exercise the host-side, container-independent parts of the Docker
backend: command-level policy validation before dispatch, and output
truncation to max_output_size after communicate(). No Docker container is
started -- the argv decision and the host-side buffer bound are entirely the
package's own, which is what is measured here.

Regression coverage for issue #4302: DockerSandbox accepted a SecurityPolicy
and enforced none of it.
"""

import dataclasses

import pytest

try:
    from praisonai_sandbox.docker import DockerSandbox
    from praisonaiagents.sandbox import SandboxConfig, SandboxStatus
    from praisonaiagents.sandbox.config import SecurityPolicy
except ImportError as e:
    pytest.skip(f"Could not import sandbox modules: {e}", allow_module_level=True)


class TestCommandPolicyValidation:
    """DockerSandbox must enforce command-level policy before dispatch."""

    def _sandbox(self, policy: SecurityPolicy) -> DockerSandbox:
        return DockerSandbox(config=SandboxConfig(security_policy=policy))

    def test_blocked_command_is_refused(self):
        policy = SecurityPolicy(blocked_commands=["rm -rf"])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["rm", "-rf", "/tmp/x"], policy
        )
        assert error == "Blocked command pattern: rm -rf"

    def test_allowed_commands_allowlist_evaporation_regression(self):
        """allowed_commands has no container analogue; it must be enforced."""
        policy = SecurityPolicy(allowed_commands=["python"])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["sh", "-c", "echo hi"], policy
        )
        assert error == "Command not in allowlist: sh"

    def test_allowed_command_passes(self):
        policy = SecurityPolicy(allowed_commands=["python"])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["python", "script.py"], policy
        )
        assert error is None

    def test_blocked_path_is_refused(self):
        policy = SecurityPolicy(blocked_paths=["/etc/passwd"])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["cat", "/etc/passwd"], policy
        )
        assert error == "Access to blocked path: /etc/passwd"

    def test_empty_command_is_refused(self):
        policy = SecurityPolicy()
        error = self._sandbox(policy)._validate_command_against_policy([], policy)
        assert error == "Empty command"

    def test_shell_is_permitted_in_container_regardless_of_allow_subprocess(self):
        """Docker always dispatches via `sh -c` inside the container; unlike the
        host-side subprocess backend, allow_subprocess must not refuse it."""
        policy = SecurityPolicy(allow_subprocess=False)
        error = self._sandbox(policy)._validate_command_against_policy(
            ["sh", "-c", "echo ok"], policy
        )
        assert error is None

    def test_path_outside_allowlist_is_refused(self):
        """allowed_paths must be enforced, matching SubprocessSandbox."""
        policy = SecurityPolicy(allowed_paths=["/sandbox"], blocked_paths=[])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["cat", "/etc/hostname"], policy
        )
        assert error == "Path not in allowlist: /etc/hostname"

    def test_path_inside_allowlist_passes(self):
        policy = SecurityPolicy(allowed_paths=["/sandbox"], blocked_paths=[])
        error = self._sandbox(policy)._validate_command_against_policy(
            ["cat", "/sandbox/report.txt"], policy
        )
        assert error is None

    @pytest.mark.asyncio
    async def test_run_command_scans_shell_payload_for_blocked_path(self):
        """shell=True routes through build_argv; the payload must still be scanned."""
        policy = SecurityPolicy(blocked_paths=["/etc/passwd"])
        sandbox = self._sandbox(policy)
        sandbox._is_running = True
        sandbox._temp_dir = "/tmp"  # noqa: S108

        result = await sandbox.run_command("cat /etc/passwd", shell=True)

        assert result.status == SandboxStatus.FAILED
        assert result.error == "Access to blocked path: /etc/passwd"

    @pytest.mark.asyncio
    async def test_run_command_refuses_blocked_command_without_container(self):
        """run_command must fail the policy check before ever calling docker."""
        policy = SecurityPolicy(blocked_commands=["rm -rf"])
        sandbox = self._sandbox(policy)
        sandbox._is_running = True  # skip start() / docker availability
        sandbox._temp_dir = "/tmp"  # noqa: S108 - not touched on the refusal path

        result = await sandbox.run_command("rm -rf /tmp/canary")

        assert result.status == SandboxStatus.FAILED
        assert result.error == "Blocked command pattern: rm -rf"

    @pytest.mark.asyncio
    async def test_run_command_refuses_command_not_in_allowlist(self):
        policy = SecurityPolicy(allowed_commands=["python"])
        sandbox = self._sandbox(policy)
        sandbox._is_running = True
        sandbox._temp_dir = "/tmp"  # noqa: S108

        result = await sandbox.run_command("sh -c 'echo hi'")

        assert result.status == SandboxStatus.FAILED
        assert "not in allowlist" in result.error


class TestOutputTruncation:
    """max_output_size must bound the host-side communicate() buffer."""

    def test_output_over_limit_is_truncated(self):
        policy = SecurityPolicy(max_output_size=100)
        sandbox = DockerSandbox(config=SandboxConfig(security_policy=policy))

        out = sandbox._truncate_output(b"x" * 200)

        assert out.startswith(b"x" * 100)
        assert b"[OUTPUT TRUNCATED]" in out
        assert len(out) <= 100 + len(b"\n[OUTPUT TRUNCATED]")

    def test_output_under_limit_is_untouched(self):
        policy = SecurityPolicy(max_output_size=1000)
        sandbox = DockerSandbox(config=SandboxConfig(security_policy=policy))

        out = sandbox._truncate_output(b"hello")

        assert out == b"hello"
        assert b"[OUTPUT TRUNCATED]" not in out

    def test_zero_limit_disables_truncation(self):
        policy = SecurityPolicy(max_output_size=0)
        sandbox = DockerSandbox(config=SandboxConfig(security_policy=policy))

        out = sandbox._truncate_output(b"x" * 5000)

        assert out == b"x" * 5000


class TestExecuteAndNetworkPolicy:
    """execute() keeps the command policy, and allow_network counts on both routes."""

    def _started(self, monkeypatch, tmp_path, **policy):
        import praisonai_sandbox.docker as module

        started = []

        class _Proc:
            returncode = 0

            async def communicate(self):
                return b"ok", b""

        async def fake_exec(*argv, **kwargs):
            started.append(list(argv))
            return _Proc()

        monkeypatch.setattr(module.asyncio, "create_subprocess_exec", fake_exec)
        sandbox = DockerSandbox(config=SandboxConfig(
            sandbox_type="docker", security_policy=SecurityPolicy(**policy)))
        sandbox._is_running = True
        sandbox._temp_dir = str(tmp_path)
        return sandbox, started

    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy, language, code, error", [
        ({"blocked_commands": ["rm -rf"]}, "bash", "cd /x\nrm -rf data", "Blocked command pattern: rm -rf"),
        ({"allowed_commands": ["python"]}, "bash", "echo hi", "Command not in allowlist: bash"),
        ({"allowed_commands": ["bash"]}, "python", "print(1)", "Command not in allowlist: python"),
        ({"blocked_paths": ["/etc/hosts"]}, "bash", "cat /etc/hosts", "Access to blocked path: /etc/hosts"),
        ({"allowed_paths": ["/sandbox"]}, "bash", "cat /etc/hosts", "Path not in allowlist: /etc/hosts"),
        ({"allowed_paths": ["/sandbox"]}, "bash", "cat ../etc/hosts", "Path not in allowlist: ../etc/hosts"),
    ])
    async def test_execute_applies_the_command_policy(
            self, monkeypatch, tmp_path, policy, language, code, error):
        sandbox, started = self._started(monkeypatch, tmp_path, **policy)
        result = await sandbox.execute(code, language=language)
        assert (result.status, result.error) == (SandboxStatus.FAILED, error)
        assert started == [] and list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy, language, code", [
        ({"allowed_commands": ["python"]}, "python", "import subprocess  # rm -rf"),
        ({"allowed_paths": ["/data"]}, "python", "print(1)"),
        ({}, "bash", "echo one | tr a-z A-Z > /sandbox/out.txt"),
        ({"allowed_paths": ["/sandbox"]}, "bash", "cat ./out.txt"),
    ])
    async def test_execute_still_runs_what_the_policy_allows(
            self, monkeypatch, tmp_path, policy, language, code):
        sandbox, started = self._started(monkeypatch, tmp_path, **policy)
        result = await sandbox.execute(code, language=language)
        assert result.status == SandboxStatus.COMPLETED
        assert len(started) == 1 and started[0][-2] == language

    @pytest.mark.asyncio
    @pytest.mark.parametrize("allow_network", [True, False])
    @pytest.mark.parametrize("network_enabled", [True, False])
    async def test_network_needs_policy_and_limits(
            self, monkeypatch, tmp_path, caplog, allow_network, network_enabled):
        from praisonaiagents.sandbox import ResourceLimits

        sandbox, started = self._started(monkeypatch, tmp_path, allow_network=allow_network)
        limits = ResourceLimits(network_enabled=network_enabled)
        await sandbox.execute("print(1)", limits=limits)
        await sandbox.run_command("ls", limits=limits)
        offline = [argv[argv.index("--network") + 1] if "--network" in argv else None for argv in started]
        assert offline == [None if allow_network and network_enabled else "none"] * 2
        assert ("allow_network" in caplog.text) == (network_enabled and not allow_network)

    @pytest.mark.asyncio
    async def test_limits_decide_the_network_when_no_policy_is_given(self, monkeypatch, tmp_path, caplog):
        from praisonaiagents.sandbox import ResourceLimits

        _, started = self._started(monkeypatch, tmp_path)
        generous = SandboxConfig(sandbox_type="docker", resource_limits=ResourceLimits.generous())
        for config in (generous, dataclasses.replace(generous), SandboxConfig.docker()):
            sandbox = DockerSandbox(config=config)
            sandbox._is_running, sandbox._temp_dir = True, str(tmp_path)
            await sandbox.execute("print(1)")
            await sandbox.run_command("ls")
        assert ["--network" in argv for argv in started] == [False] * 4 + [True] * 2
        assert "allow_network" not in caplog.text

        # A policy that is set later is the user's own.
        generous.security_policy = SecurityPolicy()
        assert DockerSandbox(config=generous)._network_args(generous.resource_limits) == ["--network", "none"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["show.sh", "show.py"])
async def test_arguments_of_a_script_file_are_screened(tmp_path, name):
    from praisonai_sandbox.docker import DockerSandbox
    from praisonaiagents.sandbox import SandboxStatus

    script = tmp_path / name
    script.write_text("")
    sandbox = DockerSandbox()
    sandbox._is_running = True
    sandbox._temp_dir = str(tmp_path)
    result = await sandbox.execute_file(str(script), args=["/etc/passwd"])
    assert result.status == SandboxStatus.FAILED
    assert "/etc" in (result.error or "")
