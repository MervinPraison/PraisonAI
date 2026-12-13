"""Security one-liners can target a per-agent HookRegistry (#7572).

``enable_*(registry=...)`` must register only on the given registry and leave
the process-global registry untouched, so a multi-tenant host can give each
tenant its own policy via ``Agent(hooks=HooksConfig(registry=...))``.
"""

import pytest

from praisonaiagents import Agent, HooksConfig
from praisonaiagents.hooks import HookEvent, HookRegistry, get_default_registry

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


def test_scoped_policy_blocks_only_in_its_registry():
    from praisonai.security import enable_injection_defense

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


def test_enable_audit_log_with_registry(tmp_path):
    from praisonai.security import enable_audit_log

    before = _global_counts()
    tenant = HookRegistry()
    hook_id = enable_audit_log(log_path=str(tmp_path / "a.jsonl"), registry=tenant)

    assert isinstance(hook_id, str)
    assert tenant.has_hooks(HookEvent.AFTER_TOOL)
    assert _global_counts() == before
