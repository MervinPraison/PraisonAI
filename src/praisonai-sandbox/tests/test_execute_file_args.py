"""execute_file() passes its arguments on and runs shell files with bash."""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from praisonai_sandbox.docker import DockerSandbox
from praisonai_sandbox.subprocess import SubprocessSandbox
from praisonaiagents.sandbox import SandboxConfig, SandboxStatus
from praisonaiagents.sandbox.config import SecurityPolicy

ARGS = ["one", "two words", "$HOME;id", ""]


def _write(folder, name, text):
    path = folder / name
    path.write_text(text)
    return str(path)


async def _run(path, args=None, **policy):
    policy = SecurityPolicy(allow_network=True, **policy)
    sandbox = SubprocessSandbox(SandboxConfig(security_policy=policy))
    try:
        return await sandbox.execute_file(path, args=args)
    finally:
        await sandbox.stop()


@pytest.mark.asyncio
async def test_a_python_file_gets_its_arguments(tmp_path):
    path = _write(tmp_path, "a.py", "import sys; print(sys.argv[1:])")
    assert (await _run(path, ARGS)).stdout.strip() == repr(ARGS)
    assert (await _run(path, [1])).stdout.strip() == "['1']"
    assert (await _run(path)).stdout.strip() == "[]"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["a.sh", "a.bash"])
async def test_a_shell_file_runs_in_bash(tmp_path, name):
    path = _write(tmp_path, name, 'for a in "$@"; do echo "[$a]"; done')
    result = await _run(path, ARGS, allow_subprocess=True)
    assert result.stdout.splitlines() == [f"[{a}]" for a in ARGS]


@pytest.mark.asyncio
async def test_a_shell_file_needs_allow_subprocess(tmp_path):
    result = await _run(_write(tmp_path, "a.sh", "echo hi"))
    assert result.status == SandboxStatus.FAILED
    assert "Subprocess execution is disabled" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("name, code", [
    ("a.py", "import sys; print(open(sys.argv[1]).read())"), ("a.sh", 'cat "$1"')])
async def test_a_blocked_path_in_an_argument_is_refused(tmp_path, name, code):
    result = await _run(_write(tmp_path, name, code), ["/etc/passwd"], allow_subprocess=True)
    assert result.status == SandboxStatus.FAILED
    assert "Access to blocked path: /etc/passwd" in result.error
    assert result.stdout == ""


@pytest.mark.asyncio
async def test_python_arguments_are_not_commands(tmp_path):
    """'dd' is a blocked command; the word 'address' must not be refused."""
    path = _write(tmp_path, "a.py", "import sys; print(sys.argv[1])")
    result = await _run(path, ["address"], allowed_commands=["ls"])
    assert result.stdout.strip() == "address"


@pytest.mark.asyncio
@pytest.mark.parametrize("name, interpreter", [("a.py", "python"), ("a.sh", "bash")])
async def test_docker_gets_the_arguments_as_separate_items(tmp_path, name, interpreter):
    sandbox = DockerSandbox()
    sandbox._is_running = True
    sandbox._temp_dir = str(tmp_path)
    process = Mock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start:
        await sandbox.execute_file(_write(tmp_path, name, "code"), args=ARGS)

    argv = list(start.call_args.args)
    assert argv[-5].startswith("/sandbox/code_")
    assert argv[-6] == interpreter
    assert argv[-4:] == ARGS


@pytest.mark.asyncio
async def test_a_path_object_is_accepted(tmp_path):
    from pathlib import Path

    result = await _run(Path(_write(tmp_path, "a.py", "print('ok')")))
    assert result.status == SandboxStatus.COMPLETED, result.error


@pytest.mark.parametrize(
    "path, expected",
    [
        ("run.sh", True),
        ("run.bash", True),
        ("RUN.SH", True),
        ("dir/script.BASH", True),
        ("app.py", False),
        ("script.sh.bak", False),
        ("", False),
    ],
)
def test_is_shell_script_helper(path, expected):
    from pathlib import Path
    from praisonai_sandbox._shell import is_shell_script

    assert is_shell_script(path) is expected
    if path:
        assert is_shell_script(Path(path)) is expected


def test_backends_share_is_shell_script_helper():
    from pathlib import Path
    import praisonai_sandbox

    pkg_dir = Path(praisonai_sandbox.__file__).parent
    for name in ("docker.py", "subprocess.py", "daytona.py", "e2b.py", "novita.py", "sandlock.py", "modal.py"):
        text = (pkg_dir / name).read_text(encoding="utf-8")
        assert '.endswith((".sh", ".bash"))' not in text, f"{name} duplicates shell extension check"
        assert ".endswith(('.sh', '.bash'))" not in text, f"{name} duplicates shell extension check"
        assert "is_shell_script" in text, f"{name} does not use shared is_shell_script helper"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["RUN.SH", "SCRIPT.BASH"])
async def test_uppercase_shell_file_executes_in_bash(tmp_path, name):
    path = _write(tmp_path, name, 'for a in "$@"; do echo "[$a]"; done')
    result = await _run(path, ARGS, allow_subprocess=True)
    assert result.status == SandboxStatus.COMPLETED, result.error
    assert result.stdout.splitlines() == [f"[{a}]" for a in ARGS]

    denied = await _run(path, ARGS, allow_subprocess=False)
    assert denied.status == SandboxStatus.FAILED
    assert "Subprocess execution is disabled" in denied.error


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["script.sh.bak", "script.bash.py"])
async def test_non_shell_suffix_executes_as_python_not_bash(tmp_path, name):
    path = _write(tmp_path, name, "import sys; print(sys.argv[1:])")
    result = await _run(path, ARGS, allow_subprocess=False)
    assert result.status == SandboxStatus.COMPLETED, result.error
    assert result.stdout.strip() == repr(ARGS)


@pytest.mark.asyncio
@pytest.mark.parametrize("name, interpreter", [("RUN.SH", "bash"), ("script.sh.bak", "python")])
async def test_docker_handles_uppercase_shell_and_non_shell_paths(tmp_path, name, interpreter):
    sandbox = DockerSandbox()
    sandbox._is_running = True
    sandbox._temp_dir = str(tmp_path)
    process = Mock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as start:
        await sandbox.execute_file(_write(tmp_path, name, "code"), args=ARGS)

    argv = list(start.call_args.args)
    assert argv[-6] == interpreter
    assert argv[-4:] == ARGS
