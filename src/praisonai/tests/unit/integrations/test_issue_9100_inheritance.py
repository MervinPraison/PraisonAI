"""Tests for Issue #9100: canonical HostedAgent/LocalAgent inheritance and __all__."""

import warnings

import pytest


def test_hosted_agent_holds_implementation_and_anthropic_is_deprecated_subclass():
    from praisonai.integrations.hosted_agent import HostedAgent, HostedAgentConfig
    from praisonai.integrations.managed_agents import AnthropicManagedAgent, ManagedConfig

    assert issubclass(AnthropicManagedAgent, HostedAgent)
    assert not issubclass(HostedAgent, AnthropicManagedAgent)
    assert HostedAgentConfig is ManagedConfig

    hosted = HostedAgent(provider="anthropic", api_key="test-key")
    assert isinstance(hosted, HostedAgent)
    assert not isinstance(hosted, AnthropicManagedAgent)

    with pytest.warns(DeprecationWarning, match="HostedAgent"):
        legacy = AnthropicManagedAgent(api_key="test-key")
    assert isinstance(legacy, AnthropicManagedAgent)
    assert isinstance(legacy, HostedAgent)


def test_local_agent_holds_implementation_and_local_managed_is_deprecated_subclass():
    from praisonai.integrations.local_agent import LocalAgent, LocalAgentConfig
    from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig

    assert issubclass(LocalManagedAgent, LocalAgent)
    assert not issubclass(LocalAgent, LocalManagedAgent)
    assert LocalAgentConfig is LocalManagedConfig

    local = LocalAgent(config=LocalAgentConfig(model="gpt-6-luna"))
    assert isinstance(local, LocalAgent)
    assert not isinstance(local, LocalManagedAgent)

    with pytest.warns(DeprecationWarning, match="LocalAgent"):
        legacy = LocalManagedAgent(config=LocalManagedConfig(model="gpt-6-luna"))
    assert isinstance(legacy, LocalManagedAgent)
    assert isinstance(legacy, LocalAgent)


def test_top_level_all_removes_legacy_names_while_keeping_lazy_imports():
    import praisonai

    canonical = {"HostedAgent", "HostedAgentConfig", "LocalAgent", "LocalAgentConfig"}
    legacy = {
        "ManagedAgent",
        "ManagedConfig",
        "AnthropicManagedAgent",
        "LocalManagedAgent",
        "LocalManagedConfig",
        "SandboxedAgent",
        "SandboxedAgentConfig",
    }

    assert canonical.issubset(set(praisonai.__all__))
    assert legacy.isdisjoint(set(praisonai.__all__))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for name in legacy:
            assert getattr(praisonai, name) is not None
