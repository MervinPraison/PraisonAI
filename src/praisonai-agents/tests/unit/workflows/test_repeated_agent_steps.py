"""Sequential workflow steps may use the same agent more than once."""

from praisonaiagents.agent.agent import Agent
from praisonaiagents.workflows import Workflow


def test_workflow_reuses_agent_after_another_step(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Agent, "_default_model", "gpt-4o-mini")
    monkeypatch.setattr(Agent, "_default_model_checked", True)
    monkeypatch.setattr(Agent, "_env_output_mode", "")
    monkeypatch.setattr(Agent, "_env_output_checked", True)
    calls = []

    def chat(self, prompt, *args, **kwargs):
        calls.append(self.name)
        return f"{self.name}: {prompt}"

    monkeypatch.setattr(Agent, "chat", chat)
    writer = Agent(name="writer", instructions="Write", llm="gpt-4o-mini")
    editor = Agent(name="editor", instructions="Review", llm="gpt-4o-mini")
    result = Workflow(steps=[writer, editor, writer]).start("bees")
    assert result["status"] == "completed"
    assert calls == ["writer", "editor", "writer"]
