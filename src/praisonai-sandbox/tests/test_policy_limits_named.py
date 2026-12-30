"""Remote sandboxes refuse a policy that they can't keep; Docker keeps what it can."""
import pytest

from praisonai_sandbox._enforce import UnenforceablePolicyError
from praisonai_sandbox.docker import DockerSandbox
from praisonaiagents.sandbox import ResourceLimits, SandboxConfig
from praisonaiagents.sandbox.config import SecurityPolicy


def _remote(name, config):
    if name == "ssh":
        from praisonai_sandbox.ssh import SSHSandbox
        return SSHSandbox(host="example.com", config=config)
    from praisonai_sandbox._registry import SandboxRegistry
    return SandboxRegistry.default().resolve(name)(config=config)


REMOTE = ["e2b", "novita", "daytona", "modal", "ssh"]


@pytest.mark.parametrize("name", REMOTE)
def test_a_strict_policy_stops_and_names_its_limits(name):
    with pytest.raises(UnenforceablePolicyError) as error:
        _remote(name, SandboxConfig(sandbox_type=name, security_policy=SecurityPolicy.strict()))
    for limit in ("allow_network=False", "allow_file_write=False", "max_output_size=102400"):
        assert limit in str(error.value)


@pytest.mark.parametrize("name", REMOTE)
@pytest.mark.parametrize("policy", [
    dict(allowed_commands=["python"]), dict(allowed_imports=["json"]), dict(allowed_paths=["/data"]),
    dict(blocked_commands=["curl"]), dict(blocked_commands=SecurityPolicy().blocked_commands[:1]),
    dict(max_output_size=2048), dict(max_output_size=2 * 1024 * 1024), dict(blocked_imports=["socket"]), dict(blocked_paths=["/data"])])
def test_each_list_of_the_users_own_counts(name, policy):
    field, = policy
    with pytest.raises(UnenforceablePolicyError, match=field):
        _remote(name, SandboxConfig(
            sandbox_type=name, security_policy=SecurityPolicy(allow_network=True, **policy)))


@pytest.mark.parametrize("name", REMOTE)
@pytest.mark.parametrize("config", [
    None, {}, dict(security_policy=SecurityPolicy.permissive()),
    dict(security_policy=SecurityPolicy(allow_network=True)),
    dict(security_policy=SecurityPolicy(allow_network=True, max_output_size=0))])
def test_the_default_and_an_open_policy_start_as_before(name, config):
    _remote(name, None if config is None else SandboxConfig(sandbox_type=name, **config))


def test_the_manager_hands_its_policy_to_modal():
    import asyncio

    from praisonaiagents.sandbox.manager import SandboxManager

    manager = SandboxManager(SandboxConfig(sandbox_type="modal", security_policy=SecurityPolicy.strict()))
    with pytest.raises(UnenforceablePolicyError):
        asyncio.run(manager._create_sandbox())


def _docker_commands(monkeypatch, tmp_path, **config):
    """The argv of execute() and of run_command(), without a Docker daemon."""
    import asyncio

    seen = []

    class Process:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def start(*argv, **kwargs):
        seen.append(list(argv))
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    sandbox = DockerSandbox(config=SandboxConfig(sandbox_type="docker", **config))
    sandbox._is_running, sandbox._temp_dir = True, str(tmp_path)

    async def go():
        await sandbox.execute("print(1)", limits=ResourceLimits())
        await sandbox.run_command("echo hi", limits=ResourceLimits())

    asyncio.run(go())
    runs = [argv for argv in seen if argv[:2] == ["docker", "run"]]
    assert len(runs) == 2
    return runs


def _options(argv):
    """What stands before the image: later words belong to the command."""
    return argv[:next(i for i, word in enumerate(argv) if word.startswith("python:"))]


def test_docker_gives_no_extra_rights(monkeypatch, tmp_path):
    for argv in _docker_commands(monkeypatch, tmp_path):
        options = " ".join(_options(argv))
        assert "--cap-drop=ALL --cap-add=DAC_OVERRIDE --cap-add=FOWNER --cap-add=CHOWN --security-opt no-new-privileges" in options
        assert "--read-only" not in options


def test_docker_rights_can_be_asked_for(monkeypatch, tmp_path):
    for argv in _docker_commands(monkeypatch, tmp_path, metadata={"docker_privileges": "default"}):
        assert not any(word.startswith(("--cap", "--security-opt")) for word in argv)


def test_docker_keeps_a_policy_without_file_writes(monkeypatch, tmp_path):
    for argv in _docker_commands(monkeypatch, tmp_path, security_policy=SecurityPolicy.strict()):
        options = _options(argv)
        assert "--read-only" in options
        assert options[options.index("-v") + 1].endswith(":ro")
