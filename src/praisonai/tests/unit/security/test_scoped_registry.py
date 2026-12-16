"""Security one-liners can target a per-agent HookRegistry (#7572).

``enable_*(registry=...)`` must register only on the given registry and leave
the process-global registry untouched, so a multi-tenant host can give each
tenant its own policy via ``Agent(hooks=HooksConfig(registry=...))``.
"""

import json

import pytest

from praisonaiagents import Agent, HooksConfig
from praisonaiagents.cli_backend.protocols import CliBackendResult
from praisonaiagents.hooks import HookEvent, HookRegistry, add_hook, get_default_registry, remove_hook

_EVENTS = (HookEvent.BEFORE_TOOL, HookEvent.BEFORE_AGENT, HookEvent.AFTER_TOOL)


def _global_counts():
    reg = get_default_registry()
    return {e: len(reg.get_hooks(e)) for e in _EVENTS}


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def test_enable_security_with_registry_does_not_touch_global(tmp_path):
    from praisonai.security import enable_security

    before = _global_counts()
    tenant = HookRegistry()
    ids = enable_security(log_path=str(tmp_path / "audit.jsonl"), registry=tenant)

    assert _global_counts() == before
    for event in _EVENTS:
        assert tenant.has_hooks(event)
    for hook_id in (*ids["injection"].values(), ids["audit"]):
        assert tenant.unregister(hook_id)
    assert not any(tenant.has_hooks(event) for event in _EVENTS)


def test_scoped_policy_blocks_and_audits_only_its_own_tools(tmp_path):
    from praisonai.security import enable_audit_log, enable_injection_defense

    def echo(text: str) -> str:
        """Return the supplied text."""
        return text

    tenant_a, tenant_b = HookRegistry(), HookRegistry()
    enable_injection_defense(
        extra_patterns=[r"blue umbrella"], block_threshold=1, registry=tenant_a,
    )
    enable_injection_defense(
        extra_patterns=[r"green backpack"], block_threshold=1, registry=tenant_b,
    )
    log_a, log_b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    enable_audit_log(log_path=str(log_a), registry=tenant_a)
    enable_audit_log(log_path=str(log_b), registry=tenant_b)
    agent_a = Agent(name="Tenant A", tools=[echo], hooks=HooksConfig(registry=tenant_a))
    agent_b = Agent(name="Tenant B", tools=[echo], hooks=HooksConfig(registry=tenant_b))

    assert "blocked by security policy" in agent_a.execute_tool(
        "echo", {"text": "blue umbrella"},
    )
    assert agent_b.execute_tool("echo", {"text": "blue umbrella"}) == "blue umbrella"
    assert "blocked by security policy" in agent_b.execute_tool(
        "echo", {"text": "green backpack"},
    )
    assert agent_a.execute_tool("echo", {"text": "green backpack"}) == "green backpack"

    entry_a, = (json.loads(line) for line in log_a.read_text().splitlines())
    entry_b, = (json.loads(line) for line in log_b.read_text().splitlines())
    assert entry_a["tool_input"] == {"text": "green backpack"}
    assert entry_b["tool_input"] == {"text": "blue umbrella"}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "achat"])
async def test_scoped_before_agent_uses_only_the_selected_registry(method):
    from praisonai.security import enable_injection_defense

    class Backend:
        async def execute(self, prompt, **kwargs):
            return CliBackendResult(content="ok")

        async def stream(self, prompt, **kwargs):
            yield "ok"

    async def chat(agent, prompt):
        result = getattr(agent, method)(prompt)
        return await result if method == "achat" else result

    global_prompts = []
    hook_id = add_hook("before_agent", lambda data: global_prompts.append(data.prompt))
    try:
        scoped = HookRegistry()
        enable_injection_defense(
            extra_patterns=[r"blue umbrella"], block_threshold=1, registry=scoped,
        )
        scoped_agent = Agent(
            name="Scoped", cli_backend=Backend(), hooks=HooksConfig(registry=scoped),
        )
        default_agent = Agent(name="Default", cli_backend=Backend())

        assert await chat(scoped_agent, "blue umbrella") is None
        assert await chat(scoped_agent, "green backpack") == "ok"
        assert await chat(default_agent, "blue umbrella") == "ok"
        assert global_prompts == ["blue umbrella"]
    finally:
        remove_hook(hook_id)


def test_enable_audit_log_with_registry(tmp_path):
    from praisonai.security import enable_audit_log

    before = _global_counts()
    tenant = HookRegistry()
    hook_id = enable_audit_log(log_path=str(tmp_path / "a.jsonl"), registry=tenant)

    assert isinstance(hook_id, str)
    assert tenant.has_hooks(HookEvent.AFTER_TOOL)
    assert _global_counts() == before
