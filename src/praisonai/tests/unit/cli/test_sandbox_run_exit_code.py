import pytest
from praisonai.cli.features.sandbox_cli import SandboxHandler


@pytest.mark.parametrize("status, exit_code, expected", [
    ("completed", 0, 0), ("completed", None, 0), ("failed", 3, 3),
    ("failed", None, 1), ("killed", None, 1), ("timeout", None, 124), ("timeout", -1, 124),
])
def test_run_exits_with_the_outcome(status, exit_code, expected, monkeypatch):
    from praisonaiagents.sandbox import SandboxResult, SandboxStatus
    from praisonai_sandbox._registry import SandboxRegistry

    class Sandbox:
        async def start(self): pass
        async def stop(self): pass
        async def execute(self, code, limits=None):
            return SandboxResult(status=SandboxStatus(status), exit_code=exit_code)

    monkeypatch.setattr(SandboxRegistry, "resolve", lambda self, name: Sandbox)
    with pytest.raises(SystemExit) as stop:
        SandboxHandler().run(code="x")
    assert stop.value.code == expected


@pytest.mark.parametrize("options, expected", [({}, 2), ({"file": "/no/such/file.py"}, 1)])
def test_run_without_code_fails(options, expected):
    with pytest.raises(SystemExit) as stop:
        SandboxHandler().run(**options)
    assert stop.value.code == expected
