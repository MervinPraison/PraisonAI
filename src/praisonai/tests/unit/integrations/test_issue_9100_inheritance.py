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


def test_hosted_and_anthropic_positional_constructor_arguments():
    from praisonai.integrations.hosted_agent import HostedAgent, HostedAgentConfig
    from praisonai.integrations.managed_agents import AnthropicManagedAgent, ManagedConfig

    cfg = HostedAgentConfig(model="claude-sonnet-5-5", system="Be concise.")
    hosted = HostedAgent("anthropic", cfg)
    assert isinstance(hosted, HostedAgent)
    assert hosted.provider == "anthropic"
    assert hosted.api_key is None or isinstance(hosted.api_key, str)
    assert hosted._cfg["model"] == "claude-sonnet-5-5"
    assert hosted._cfg["system"] == "Be concise."

    legacy_cfg = ManagedConfig(model="claude-haiku-4-5", system="Legacy prompt.")
    with pytest.warns(DeprecationWarning, match="HostedAgent"):
        legacy = AnthropicManagedAgent("anthropic", "sk-legacy-123", legacy_cfg)
    assert isinstance(legacy, AnthropicManagedAgent)
    assert isinstance(legacy, HostedAgent)
    assert legacy.provider == "anthropic"
    assert legacy.api_key == "sk-legacy-123"
    assert legacy._cfg["model"] == "claude-haiku-4-5"
    assert legacy._cfg["system"] == "Legacy prompt."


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


def test_top_level_all_preserves_legacy_names_during_deprecation():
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
    assert legacy.issubset(set(praisonai.__all__))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for name in legacy:
            assert getattr(praisonai, name) is not None
