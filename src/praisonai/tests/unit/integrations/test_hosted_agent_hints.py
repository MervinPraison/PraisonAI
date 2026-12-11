"""HostedAgent's unavailable-provider hint reads compute names from the registry.

The hint used to come from a hard-coded set inside ``hosted_agent.py``, so a
new compute plugin needed an edit to the class the registry was meant to
decouple from (#7011). It also recommended the deprecated ``compute=`` spelling.
"""
from unittest.mock import patch

from praisonai.integrations.hosted_agent import HostedAgent

_BRIDGE = "praisonaiagents.managed._compute_bridge.available_providers"


def test_ssh_hint_supplies_connection_details():
    msg = HostedAgent._unavailable_provider_message("ssh")
    assert "SSHSandbox(host=" in msg
    assert "tools_run_on" in msg
    assert "tools_run_on='ssh'" not in msg


def test_registered_compute_plugin_gets_tools_run_on_hint():
    with patch(_BRIDGE, return_value=["acme-cloud"]):
        msg = HostedAgent._unavailable_provider_message("acme-cloud")
    assert "not yet available" in msg
    assert "LocalAgent(tools_run_on='acme-cloud'" in msg
    assert "compute=" not in msg


def test_unknown_provider_hint_avoids_deprecated_compute_kwarg():
    with patch(_BRIDGE, return_value=[]):
        msg = HostedAgent._unavailable_provider_message("nonesuch")
    assert "tools_run_on=" in msg
    assert "compute=" not in msg


def test_llm_provider_hint_points_at_local_agent_model():
    msg = HostedAgent._unavailable_provider_message("openai")
    assert "LocalAgentConfig(model=" in msg


def test_compute_discovery_failure_falls_back_to_generic_hint():
    with patch(_BRIDGE, side_effect=RuntimeError("boom")):
        msg = HostedAgent._unavailable_provider_message("acme-cloud")
    assert "not yet available" in msg
    assert "LocalAgent(tools_run_on='e2b'" in msg
