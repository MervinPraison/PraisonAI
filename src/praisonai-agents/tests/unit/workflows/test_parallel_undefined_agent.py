"""A parallel branch naming an agent that is not defined is an error.

A sequential step or a route with an unknown agent raised ValueError, but a
parallel branch with one was silently dropped, so a typo ran the workflow
with fewer branches.
"""
import pytest

from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL_NAME", "MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)

AGENTS = """
name: fan-out
agents:
  researcher: {role: Researcher, goal: research, instructions: research}
  writer: {role: Writer, goal: write, instructions: write}
"""


def test_undefined_agent_in_parallel_branch_raises():
    yaml_content = AGENTS + """
steps:
  - name: fanout
    parallel:
      - agent: researcher
        action: "Research {{input}}"
      - agent: writter
        action: "Write about {{input}}"
"""
    with pytest.raises(ValueError, match="writter"):
        YAMLWorkflowParser().parse_string(yaml_content)


def test_defined_agents_in_parallel_are_all_kept():
    yaml_content = AGENTS + """
steps:
  - name: fanout
    parallel:
      - agent: researcher
        action: "Research {{input}}"
      - agent: writer
        action: "Write about {{input}}"
"""
    workflow = YAMLWorkflowParser().parse_string(yaml_content)
    assert len(workflow.steps[0].steps) == 2
