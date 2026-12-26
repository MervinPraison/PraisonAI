"""
Sandboxed Agent Backend — DEPRECATED module path.

``SandboxedAgent`` / ``SandboxedAgentConfig`` are duplicates of
``LocalAgent`` / ``LocalAgentConfig`` (``from praisonai import LocalAgent``).
Importing them from here still works and returns the same objects, with a
``DeprecationWarning``.

Local agent loop with OPTIONAL tool sandboxing.

Tools are sandboxed when tools_run_on= is provided (E2B, Modal, etc.).
Without it, tools run locally. Agent loop always stays local.

Renamed from "LocalManagedAgent" to accurately communicate that only TOOLS
run in sandbox — the agent loop (LLM calls, event handling, memory) stays local.

For true managed runtime where the ENTIRE LOOP runs remotely, see:
- AnthropicManagedAgent (Anthropic-hosted)
- E2BManagedAgent (E2B-hosted) 
- ModalManagedAgent (Modal-hosted)

Implements ``ManagedBackendProtocol`` from the Core SDK.

Usage::

    from praisonai.integrations.sandboxed_agent import SandboxedAgent, SandboxedAgentConfig
    from praisonaiagents import Agent

    sandboxed = SandboxedAgent(
        tools_run_on="e2b",  # Tools run in E2B, loop stays local
        config=SandboxedAgentConfig(
            model="gpt-6-luna",
            system="You are a coding assistant.",
        )
    )
    agent = Agent(name="coder", backend=sandboxed)
    result = agent.start("Create a Python script that prints hello")
"""

# Single source of truth: aliases are defined in managed_local.py and the
# deprecation is owned by praisonai.integrations._deprecated_alias.
__all__ = [
    "SandboxedAgent",
    "SandboxedAgentConfig",
]


def __getattr__(name):
    if name in __all__:
        from . import _deprecated_alias
        return _deprecated_alias(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")