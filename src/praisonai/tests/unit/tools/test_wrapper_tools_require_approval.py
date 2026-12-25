"""Every wrapper tool that changes something outside the agent declares that it needs approval."""
import pytest

from praisonai.tools.kanban_tools import KANBAN_TOOLS, create_kanban_agent_tools
from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.approval.registry import PERMISSION_PRESETS

NEEDS_APPROVAL = {
    "multiedit": "high",  # changes files, like edit_file
    "code_write_file": "high",
    "code_apply_diff": "high",
    "code_search_replace": "high",
    "code_execute_command": "critical",  # like execute_command
    "skill_manage": "low",  # writes skills, like the tool of praisonaiagents
    # A ready task starts an agent later, unattended, like a schedule.
    "kanban_create": "medium",
    "kanban_link": "medium",
}
# Notes and states of tasks that somebody already put on the board. A worker reports with them.
EXEMPT = {
    "kanban_list", "kanban_show", "kanban_runs", "kanban_complete", "kanban_block",
    "kanban_comment", "kanban_heartbeat",
}


@pytest.fixture(autouse=True)
def _tools():
    import praisonai.tools.multiedit  # noqa: F401
    import praisonai.tools.skill_manage  # noqa: F401


@pytest.mark.parametrize("name, risk", NEEDS_APPROVAL.items())
def test_tool_requires_approval(name, risk):
    registry = get_approval_registry()
    assert registry.is_required(name) and registry.get_risk_level(name) == risk


def test_every_kanban_tool_is_classified():
    names = {t.__name__ for t in KANBAN_TOOLS}
    assert names == EXEMPT | {n for n in NEEDS_APPROVAL if n.startswith("kanban_")}
    assert not any(get_approval_registry().is_required(n) for n in EXEMPT)


def test_every_code_tool_that_changes_something_is_listed():
    from praisonai.code import CODE_TOOLS

    free = {t.__name__ for t in CODE_TOOLS} - set(NEEDS_APPROVAL)
    assert free == {"code_read_file", "code_list_files"}


def test_tools_of_a_board_need_the_same_approvals():
    needing = {t.__name__ for t in create_kanban_agent_tools("team")
               if get_approval_registry().is_required(t.__name__)}
    assert needing == {"kanban_create_team", "kanban_link"}


def test_safe_presets_refuse_file_and_board_changes():
    for preset in ("safe", "read_only"):
        assert {"multiedit", "kanban_create", "kanban_link"} <= PERMISSION_PRESETS[preset]


@pytest.mark.parametrize("approved", [True, False])
def test_an_agent_asks_before_multiedit_changes_a_file(tmp_path, monkeypatch, approved):
    from praisonai.tools import multiedit

    class Backend:
        asked = []

        def request_approval_sync(self, request):
            self.asked.append(request.tool_name)
            return ApprovalDecision(approved=approved)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    (tmp_path / "a.txt").write_text("old")
    backend = Backend()
    backend.asked = []
    agent = Agent(name="a", instructions="i", tools=[multiedit], approval=backend)
    agent.execute_tool("multiedit", {"filepath": "a.txt", "edits": [{"old": "old", "new": "new"}]})
    assert backend.asked == ["multiedit"]
    assert (tmp_path / "a.txt").read_text() == ("new" if approved else "old")


@pytest.mark.parametrize("rule, call, changed", [
    ("edit:a.txt", {}, False),
    ("edit:*", {}, False),
    ("edit:b.txt", {}, True),
    ("edit:sub/a.txt", {"workspace_root": "sub"}, False),
    ("edit:a.txt", {"workspace_root": "sub"}, True),
])
def test_rules_on_edited_files_cover_multiedit(tmp_path, monkeypatch, rule, call, changed):
    from praisonai.tools import multiedit
    from praisonaiagents import Agent
    from praisonaiagents.approval import AutoApproveBackend

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    path = tmp_path / call.get("workspace_root", "") / "a.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text("old\n")
    agent = Agent(name="a", instructions="i", tools=[multiedit],
                  approval={"backend": AutoApproveBackend(), "permissions": {rule: "deny"}})
    result = agent.execute_tool("multiedit", {"filepath": "a.txt", "edits": [{"old": "old", "new": "new"}], **call})
    assert (path.read_text() == "new\n") is changed, result
    assert bool(result.get("permission_denied")) is not changed
