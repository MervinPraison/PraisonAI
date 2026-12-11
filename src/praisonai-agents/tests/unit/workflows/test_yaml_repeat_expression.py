"""YAML repeat expressions use the same evaluator as other workflow conditions."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser


@pytest.mark.parametrize("until, responses", [
    ("{{previous_output}} >= 8", ["3", "8"]),
    ("finished", ["working", "FINISHED successfully"]),
])
def test_yaml_repeat_stops_when_condition_matches(monkeypatch, tmp_path, until, responses):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    seen = []

    def reply(self, prompt, **kwargs):
        reply_text = (responses + ["extra", "extra"])[len(seen)]
        seen.append(reply_text)
        return reply_text

    monkeypatch.setattr(Agent, "chat", reply)
    flow = YAMLWorkflowParser().parse_string(f"""
agents:
  worker:
    role: Iterate
steps:
  - repeat:
      until: "{until}"
      max_iterations: 4
    agent: worker
    action: "Try again"
""")
    assert flow.start("begin")["status"] == "completed"
    assert seen == responses
