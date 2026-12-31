"""The prompt path sends the project rules once, and not with ``--no-rules``."""
from argparse import Namespace

import pytest


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run a prompt in a folder of its own and return what the agent got."""
    import praisonaiagents
    from praisonai.cli import PraisonAI
    from praisonai.cli.legacy import direct_prompt

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(direct_prompt, "_availability_flag", lambda _name: True)

    sent = []

    class RecordingAgent(praisonaiagents.Agent):
        def start(self, prompt, *_args, **_kwargs):
            sent.append(f"{self._build_system_prompt()}\n{prompt}")
            return "done"

        chat = run_autonomous = start

    monkeypatch.setattr(praisonaiagents, "Agent", RecordingAgent)

    def run(prompt, **args):
        cli = PraisonAI()
        cli.args = Namespace(llm="gpt-4o-mini", no_tools=True,
                             profile=False, workflow=None, verbose=0, **args)
        cli.handle_direct_prompt(prompt)
        return sent.pop()

    return run


@pytest.mark.parametrize("no_rules, copies", [(False, 1), (True, 0)])
def test_direct_prompt_rules(run, no_rules, copies, tmp_path):
    (tmp_path / "AGENTS.md").write_text("ALPHA-RULE\n")

    assert run("task", no_rules=no_rules).count("ALPHA-RULE") == copies


def test_text_of_an_attached_file_is_not_read_as_mentions(run, tmp_path):
    (tmp_path / "other.txt").write_text("OTHER-TEXT\n")
    (tmp_path / "asked.txt").write_text("ASKED-TEXT\n")
    attached = "<attached_files>\nx  =  1\nsee @file:other.txt and @other.txt\n</attached_files>"

    sent = run(f"{attached}\n\nReview", no_rules=True, attached_text=attached)
    assert sent.endswith(f"{attached}\n\nReview") and "OTHER-TEXT" not in sent

    # A mention in the prompt itself still works.
    sent = run(f"{attached}\n\nReview with @file:asked.txt", no_rules=True, attached_text=attached)
    assert sent.endswith(f"{attached}\n\nReview with")
    assert "ASKED-TEXT" in sent and "OTHER-TEXT" not in sent
