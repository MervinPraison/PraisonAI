"""The prompt path sends the project rules once, and not with ``--no-rules``."""
from argparse import Namespace

import pytest


@pytest.mark.parametrize("no_rules, copies", [(False, 1), (True, 0)])
def test_direct_prompt_rules(no_rules, copies, tmp_path, monkeypatch):
    import praisonaiagents
    from praisonai.cli import PraisonAI
    from praisonai.cli.legacy import direct_prompt

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.md").write_text("ALPHA-RULE\n")
    monkeypatch.setattr(direct_prompt, "_availability_flag", lambda _name: True)

    sent = []

    class RecordingAgent(praisonaiagents.Agent):
        def start(self, prompt, *_args, **_kwargs):
            sent.append(f"{self._build_system_prompt()}\n{prompt}")
            return "done"

        chat = run_autonomous = start

    monkeypatch.setattr(praisonaiagents, "Agent", RecordingAgent)
    cli = PraisonAI()
    cli.args = Namespace(llm="gpt-4o-mini", no_rules=no_rules, no_tools=True,
                         profile=False, workflow=None, verbose=0)
    cli.handle_direct_prompt("task")

    assert sent[0].count("ALPHA-RULE") == copies
