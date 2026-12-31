"""The A2A agent card lists BaseTool instances as skills, not only functions."""

from praisonaiagents.tools.base import BaseTool
from praisonaiagents.ui.a2a.agent_card import extract_skills_from_tools


class Calculator(BaseTool):
    name = "calculator"
    description = "Evaluate an arithmetic expression"

    def run(self, expression: str) -> str:
        return expression


def search(query: str) -> str:
    """Search the web."""
    return query


def test_card_lists_base_tool_instances(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    skills = extract_skills_from_tools([search, Calculator()])

    assert [(s.id, s.description) for s in skills] == [
        ("search", "Search the web."),
        ("calculator", "Evaluate an arithmetic expression"),
    ]
