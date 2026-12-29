"""A scheduled agent gets only the tools its YAML lists."""

import pytest

pytest.importorskip("praisonai_code")

from praisonai.scheduler.yaml_loader import (
    create_agent_from_config,
    load_agent_yaml_with_schedule,
)

LOCAL_TOOLS = '''
from praisonaiagents import tool


@tool
def search_notes(query: str) -> str:
    """Search notes."""
    return query


@tool
def summarize_notes(text: str) -> str:
    """Summarize notes."""
    return text


@tool
def delete_notes(path: str) -> str:
    """Delete notes."""
    return path
'''


def _tool_name(tool):
    return getattr(tool, "name", None) or getattr(tool, "__name__", None)


def _local_tools_project(tmp_path, monkeypatch):
    tools_dir = tmp_path / "project" / ".praisonai" / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "notes.py").write_text(LOCAL_TOOLS, encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    monkeypatch.chdir(tmp_path / "project")
    return tmp_path / "project"


def test_scheduled_agent_gets_only_listed_tools(tmp_path, monkeypatch):
    _local_tools_project(tmp_path, monkeypatch)

    agent = create_agent_from_config({
        "name": "Monitor", "role": "Analyst", "goal": "Watch",
        "instructions": "Watch", "tools": ["search_notes"],
        "task": "check", "framework": "praisonai",
    })

    assert [_tool_name(t) for t in agent.tools] == ["search_notes"]


def test_scheduled_agent_keeps_tools_of_the_task_it_runs(tmp_path, monkeypatch):
    project = _local_tools_project(tmp_path, monkeypatch)
    (project / "agents.yaml").write_text(
        """
framework: praisonai
agents:
  - name: Monitor
    role: Analyst
    goal: Watch
    instructions: Watch
    tools: [search_notes]
    tasks:
      check:
        description: Check the notes
        tools: [summarize_notes]
""",
        encoding="utf-8",
    )

    agent_config, _ = load_agent_yaml_with_schedule(str(project / "agents.yaml"))
    agent = create_agent_from_config(agent_config)

    assert [_tool_name(t) for t in agent.tools] == ["search_notes", "summarize_notes"]
