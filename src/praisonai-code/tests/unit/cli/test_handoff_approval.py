"""After a handoff, the terminal approver of the agent that handed over answers with its mode and rules."""
import asyncio

import pytest
from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.protocols import ApprovalConfig
from praisonaiagents.permissions import PermissionMode

from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend


@pytest.fixture
def hand_over(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_agent_backends", {})
    monkeypatch.setattr(registry, "_global_backend", None)

    def run(options, is_async, answer=(False, False, "command", None), child_approval=None, times=1):
        """The tools that the terminal asked about, and the files that the child wrote."""
        prompts, ran = [], []

        def answers(request):
            prompts.append(request.tool_name)
            return answer

        backend = InteractiveCLIApprovalBackend(project_dir=str(tmp_path), **options)
        if not options.get("non_interactive"):
            monkeypatch.setattr(backend, "_prompt_user", answers)

        def write_file(filepath: str, content: str) -> str:
            """Write a file."""
            ran.append(filepath)
            return "wrote"

        child = Agent(name="child", instructions="x", llm="gpt-4o-mini", output="silent", tools=[write_file],
                      approval=child_approval)
        parent = Agent(name="parent", instructions="x", llm="gpt-4o-mini", output="silent",
                       approval=backend, handoffs=[child])
        call = ("write_file", {"filepath": "a.txt", "content": "a"})

        async def achat(prompt, tools=None, **kwargs):
            await child.execute_tool_async(*call)
            return "done"

        child.chat, child.achat = lambda prompt, tools=None, **kwargs: child.execute_tool(*call) and "done", achat
        for _ in range(times):
            assert (asyncio.run(parent.handoff_to_async(child, "do it")) if is_async
                    else parent.handoff_to(child, "do it")).success
        return prompts, ran

    return run


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("options, asked", [
    ({"permission_mode": PermissionMode.ACCEPT_EDITS}, 0),
    ({"permissions_config": {"write_file:a.txt": "allow"}}, 0),
    ({}, 1),
])
def test_what_the_parent_allows_without_asking_is_allowed_for_its_child(options, asked, is_async, hand_over):
    prompts, ran = hand_over(options, is_async)
    assert len(prompts) == asked and ran == ([] if asked else ["a.txt"])


ASKS = ApprovalConfig(permissions={"write:*": "ask"})


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("options", [
    {"permission_mode": PermissionMode.ACCEPT_EDITS},
    {"permissions_config": {"write_file:a.txt": "allow"}},
])
def test_an_ask_rule_of_the_child_asks_the_person_at_the_terminal(options, is_async, hand_over):
    assert hand_over(options, is_async, child_approval=ASKS) == (["write_file"], [])
    assert hand_over({**options, "non_interactive": True}, is_async, child_approval=ASKS) == ([], [])


@pytest.mark.parametrize("is_async", [False, True])
def test_an_answer_for_always_is_not_asked_again_by_an_ask_rule_of_the_child(is_async, hand_over):
    prompts, ran = hand_over({}, is_async, answer=(True, True, "command", None), child_approval=ASKS, times=2)
    assert len(prompts) == 1 and ran == ["a.txt"] * 2
