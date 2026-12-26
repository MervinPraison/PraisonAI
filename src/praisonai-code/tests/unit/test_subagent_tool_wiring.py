"""Named subagent delegation through the CLI's real Agent tool pipeline."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalConfig
from praisonaiagents.background import job_manager
from praisonai_code.cli.commands.run import _wire_subagent_delegation


def test_named_subagent_tools_execute_and_collect_their_own_jobs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    child = SimpleNamespace(chat=Mock(return_value="review finished"))
    resolver = Mock(return_value=child)
    monkeypatch.setattr(
        "praisonai_code.cli.features.custom_definitions.build_subagent_resolver",
        lambda _, plan=False: (resolver, {"reviewer": "Reviews diffs"}),
    )
    manager = job_manager.BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: manager)

    def parent(**kwargs):
        agent_config = {"instructions": "Delegate reviews", "rules": False, "output": "silent", **kwargs}
        _wire_subagent_delegation(agent_config, None)
        return Agent(**agent_config)

    try:
        agent = parent()
        specs = {tool["function"]["name"]: tool["function"] for tool in agent._format_tools_for_completion()}
        assert set(specs) == {"spawn_subagent", "subagent_result"}
        assert "agent_name" in specs["spawn_subagent"]["parameters"]["required"]
        assert "reviewer: Reviews diffs" in specs["spawn_subagent"]["description"]
        assert "background=true to receive a job ID for subagent_result" in specs["spawn_subagent"]["description"]
        assert "job_id returned by spawn_subagent" in specs["subagent_result"]["description"]
        arguments = {"agent_name": "reviewer", "task": "Check the patch", "background": True}
        denied = parent(approval=ApprovalConfig(permissions={"spawn_subagent": "deny"}))
        assert all(tool["function"]["name"] != "spawn_subagent" for tool in denied._format_tools_for_completion())
        denied.execute_tool("spawn_subagent", arguments)
        assert not agent.execute_tool("spawn_subagent", {**arguments, "agent_name": ""})["success"]
        resolver.assert_not_called()

        job = agent.execute_tool("spawn_subagent", arguments)
        assert job["success"]
        query = {"job_id": job["job_id"], "wait": True}
        assert not parent().execute_tool("subagent_result", query)["success"]
        result = agent.execute_tool("subagent_result", query)
        assert result["status"] == "completed"
        assert "review finished" in result["result"]["output"]
        resolver.assert_called_once_with("reviewer")
        child.chat.assert_called_once_with("Check the patch")
    finally:
        manager.shutdown()


def test_legacy_sdk_leaves_existing_cli_tools_available(monkeypatch):
    def legacy_factory(allowed_agents=None):
        raise AssertionError("This SDK cannot delegate to named definitions")

    monkeypatch.setattr(
        "praisonaiagents.tools.subagent_tool.create_subagent_tool", legacy_factory,
    )
    monkeypatch.setattr(
        "praisonai_code.cli.features.custom_definitions.build_subagent_resolver",
        lambda _, plan=False: (Mock(), {"reviewer": "Reviews diffs"}),
    )
    existing_tools = [Mock()]
    config = {"tools": existing_tools}
    _wire_subagent_delegation(config, None)
    assert config["tools"] is existing_tools


@pytest.mark.parametrize("name", ["spawn_subagent", "subagent_result"])
def test_delegation_keeps_user_tools_with_the_same_name(monkeypatch, name):
    monkeypatch.setattr(
        "praisonai_code.cli.features.custom_definitions.build_subagent_resolver",
        lambda _, plan=False: (Mock(), {"reviewer": "Reviews diffs"}),
    )

    def custom_tool(task: str) -> str:
        return task

    custom_tool.__name__ = name
    config = {"tools": [custom_tool]}
    _wire_subagent_delegation(config, None)
    assert config["tools"] == [custom_tool]
