"""An answer covers a later call only if the arguments of the two can be compared."""
import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, PermissionAllowlist
from praisonaiagents.approval.registry import ApprovalRegistry
from praisonaiagents.approval.utils import build_call_target
from praisonaiagents.permissions import PermissionManager

# Keys of two types cannot be sorted, so neither call can be written as JSON.
FIRST, SECOND = {"order": {1: "tea", "to": "a"}}, {"order": {2: "gold", "to": "b"}}


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))


def test_an_approved_call_does_not_cover_another():
    registry = ApprovalRegistry()
    registry.mark_approved("pay", FIRST)
    registry.mark_approved("pay", {"order": "tea"})
    assert not registry.is_already_approved("pay", SECOND)
    assert not registry.is_already_approved("pay", SECOND, defaults={"note": ""})
    assert registry.is_already_approved("pay", {"order": "tea"})


@pytest.mark.parametrize("scope", ["session", "always"])
def test_a_lasting_answer_does_not_cover_another(scope):
    registry = ApprovalRegistry()
    registry._persist_scoped_decision("shop", "pay", FIRST, ApprovalDecision(approved=True, scope=scope), "s1")
    assert not registry._is_session_scoped("shop", "pay", SECOND, "s1")
    manager = PermissionManager(agent_name="shop")
    assert not manager.check(build_call_target("pay", SECOND)).is_allowed and not manager._approvals


def test_a_command_with_another_environment_is_another_call():
    registry = ApprovalRegistry()
    answer = ApprovalDecision(approved=True, scope="session")
    call = {"command": "make", "env": FIRST}
    registry._persist_scoped_decision("shop", "execute_command", call, answer, "s1")
    assert not registry._is_session_scoped("shop", "execute_command", {**call, "env": SECOND}, "s1")
    registry._persist_scoped_decision("shop", "execute_command", {"command": "make"}, answer, "s1")
    assert registry._is_session_scoped("shop", "execute_command", {"command": "make"}, "s1")


def test_the_agent_asks_about_each_of_them():
    asked = []

    class Backend:
        def request_approval_sync(self, request):
            asked.append(request.arguments)
            return ApprovalDecision(approved=True, scope="session")

    agent = Agent(name="shop", instructions="x", model="gpt-4o-mini", approval={"permissions": {"pay": "ask"}})
    agent._approval_backend = Backend()
    for arguments in (FIRST, SECOND, {"order": "tea"}, {"order": "tea"}):
        assert agent._check_tool_approval_sync("pay", dict(arguments))[0] is None
    assert asked == [FIRST, SECOND, {"order": "tea"}]


def test_a_tool_limited_to_paths_is_not_allowed_without_one():
    allowlist = PermissionAllowlist()
    allowlist.add_tool("write_file", paths=["./src"])
    allowlist.add_tool("list_items")
    assert not allowlist.is_allowed("write_file")
    assert allowlist.is_allowed("write_file", path="./src/a.py")
    assert allowlist.is_allowed("list_items")
