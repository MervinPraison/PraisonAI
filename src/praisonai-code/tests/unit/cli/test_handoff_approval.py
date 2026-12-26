"""After a handoff, the terminal approver of the agent that handed over answers with its mode and rules."""
import asyncio

import pytest
from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.permissions import PermissionMode

from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("options, asked", [
    ({"permission_mode": PermissionMode.ACCEPT_EDITS}, 0),
    ({"permissions_config": {"write_file:a.txt": "allow"}}, 0),
    ({}, 1),
])
def test_what_the_parent_allows_without_asking_is_allowed_for_its_child(
        options, asked, is_async, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_agent_backends", {})
    monkeypatch.setattr(registry, "_global_backend", None)
    prompts, ran = [], []

    def refuse(request):
        prompts.append(request.tool_name)
        return False, False, "command", None

    backend = InteractiveCLIApprovalBackend(project_dir=str(tmp_path), **options)
    monkeypatch.setattr(backend, "_prompt_user", refuse)

    def write_file(filepath: str, content: str) -> str:
        """Write a file."""
        ran.append(filepath)
        return "wrote"

    child = Agent(name="child", instructions="x", llm="gpt-4o-mini", output="silent", tools=[write_file])
    parent = Agent(name="parent", instructions="x", llm="gpt-4o-mini", output="silent",
                   approval=backend, handoffs=[child])
    call = ("write_file", {"filepath": "a.txt", "content": "a"})

    async def achat(prompt, tools=None, **kwargs):
        await child.execute_tool_async(*call)
        return "done"

    child.chat, child.achat = lambda prompt, tools=None, **kwargs: child.execute_tool(*call) and "done", achat
    result = asyncio.run(parent.handoff_to_async(child, "do it")) if is_async else parent.handoff_to(child, "do it")
    assert result.success
    assert len(prompts) == asked and ran == ([] if asked else ["a.txt"])
