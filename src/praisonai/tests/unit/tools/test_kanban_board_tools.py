"""Tools bound to a board keep the parameters of the tools they wrap."""

import pytest
from praisonaiagents.tools.schema import build_tool_definition

from praisonai.tools import kanban_tools


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _board_tool(name, board="team"):
    return next(
        t for t in kanban_tools.create_kanban_agent_tools(board) if t.__name__ == name
    )


def test_board_tool_schema_lists_the_parameters():
    tool = _board_tool("kanban_create_team")
    params = build_tool_definition(tool, tool.__name__)["function"]["parameters"]
    assert {"title", "body", "assignee", "status", "priority", "board"} <= set(
        params["properties"]
    )
    assert params["required"] == ["title"]


def test_board_tool_files_on_its_board(monkeypatch):
    seen = {}

    class Task:
        def to_dict(self):
            return {"id": "t1"}

    class Store:
        def create_task(self, data, idempotency_key=None):
            seen.update(data)
            return Task()

    monkeypatch.setattr(kanban_tools, "_get_kanban_store", lambda: Store())
    tool = _board_tool("kanban_create_team")
    assert tool(title="Write docs") == {"id": "t1"}
    assert seen["board"] == "team" and seen["title"] == "Write docs"
