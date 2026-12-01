"""Regression test: praisonai-code wires companion subagent tools alongside spawn_subagent."""

from __future__ import annotations

from unittest.mock import patch

from praisonai_code.cli.commands.run import _wire_subagent_delegation


def test_wire_subagent_delegation_attaches_result_and_companion_tools():
    agent_config = {"tools": []}
    fake_resolver = lambda name: None
    fake_descs = {"reviewer": "Reviews diffs"}

    with patch(
        "praisonai_code.cli.features.custom_definitions.build_subagent_resolver",
        return_value=(fake_resolver, fake_descs),
    ):
        _wire_subagent_delegation(agent_config, None)

    names = [t["name"] for t in agent_config["tools"] if isinstance(t, dict) and "name" in t]
    assert "spawn_subagent" in names
    assert "subagent_result" in names
