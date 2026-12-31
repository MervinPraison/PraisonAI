"""AgentOS and the classic CLI do not take a turn that a limit or a cancel cut for an answer.

The LiteLLM routes reply to such a turn with a notice, where the OpenAI-native route raises.
"""

import sys
from types import SimpleNamespace

import pytest
from praisonaiagents import Agent

NOTICE = "Task interrupted: timeout"


def _litellm_cut(agent):
    """End a turn of ``agent`` as the LiteLLM route does: reply with a notice and record it."""
    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    turn = chat_mixin._enter_turn(agent, SimpleNamespace(timed_out=True))
    _active_turn_cancel.get()[2]["notice"] = NOTICE
    chat_mixin._exit_turn(agent, turn)
    return NOTICE


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("cut", [True, False], ids=["cut", "answer that reads like the notice"])
def test_agentos_reports_an_error(monkeypatch, path, cut):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from praisonai import AgentOS

    async def achat(self, message, *args, **kwargs):
        return _litellm_cut(self) if cut else NOTICE

    monkeypatch.setattr(Agent, "achat", achat)
    # With an output guardrail the stream sends the whole answer in one frame.
    agent = Agent(name="a", instructions="x", guardrails=lambda output: (True, output))
    app = AgentOS(agents=[agent])
    reply = TestClient(app.get_app()).post(f"{app.config.api_prefix}{path}", json={"message": "go"})
    if path == "/chat":
        assert reply.status_code == (500 if cut else 200)
        assert reply.json()["detail" if cut else "response"] == NOTICE
    else:
        assert ('"error"' in reply.text, '"done"' in reply.text) == (cut, not cut)


@pytest.mark.parametrize("option", ["--handoff", "--final-agent"])
@pytest.mark.parametrize("cut", [True, False], ids=["cut", "answer that reads like the notice"])
def test_the_classic_cli_raises(monkeypatch, option, cut):
    from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
    from praisonai.cli.main import PraisonAI

    def start(self, prompt, **kwargs):
        if option == "--final-agent" and self.name != "FinalAgent":
            return "research"
        return _litellm_cut(self) if cut else NOTICE

    monkeypatch.setattr(Agent, "start", start)
    monkeypatch.setattr(Agent, "chat", start)
    value = "researcher,writer" if option == "--handoff" else "write a report"
    monkeypatch.setattr(sys, "argv", ["praisonai", "go", "--no-tools", "--no-rules", "--save", option, value])
    cli = PraisonAI()
    cli.args, _, _ = build_argument_parser(in_test_env=False)
    saved = []
    monkeypatch.setattr(cli, "_save_output", lambda prompt, result: saved.append(result))
    if cut:
        with pytest.raises(InterruptedError, match="timeout$"):
            cli.handle_direct_prompt("go")
        assert saved == []
    else:
        assert cli.handle_direct_prompt("go") == NOTICE
        assert saved == [NOTICE]
