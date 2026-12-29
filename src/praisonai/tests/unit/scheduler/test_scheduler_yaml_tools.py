"""A scheduled agent gets only the tools its YAML lists."""

import pytest

pytest.importorskip("praisonai_code")

from praisonai.scheduler.yaml_loader import create_agent_from_config

LOCAL_TOOLS = '''
from praisonaiagents import tool


@tool
def search_notes(query: str) -> str:
    """Search notes."""
    return query


@tool
def delete_notes(path: str) -> str:
    """Delete notes."""
    return path
'''


def _tool_name(tool):
    return getattr(tool, "name", None) or getattr(tool, "__name__", None)


def test_scheduled_agent_gets_only_listed_tools(tmp_path, monkeypatch):
    tools_dir = tmp_path / "project" / ".praisonai" / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "notes.py").write_text(LOCAL_TOOLS, encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    monkeypatch.chdir(tmp_path / "project")

    agent = create_agent_from_config({
        "name": "Monitor", "role": "Analyst", "goal": "Watch",
        "instructions": "Watch", "tools": ["search_notes"],
        "task": "check", "framework": "praisonai",
    })

    assert [_tool_name(t) for t in agent.tools] == ["search_notes"]
