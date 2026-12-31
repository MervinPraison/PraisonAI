"""A fresh team or workflow run removes only the messages that its own runs added."""
import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.agent.agent import _run_histories
from praisonaiagents.config.feature_configs import GuardrailConfig
from praisonaiagents.guardrails.llm_guardrail import LLMGuardrail


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _say(agent, *texts):
    for text in texts:
        agent.chat_history.append({"role": "user", "content": text})


def _texts(agent):
    return [message["content"] for message in agent.chat_history]


def _run(agents, runs, *texts, fresh=True):
    with _run_histories(lambda: agents, runs, fresh):
        _say(agents[0], *texts)


def test_only_the_messages_of_earlier_runs_are_removed():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _say(agent, "before")
    _run([agent], runs, "run 1")
    _say(agent, "between")
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["before", "between", "run 2"]


def test_pruning_and_another_team_leave_no_earlier_run_behind():
    agent, first, second = Agent(instructions="x", output="silent"), {}, {}
    _run([agent], first, "one a", "one b")
    _run([agent], second, "two")
    agent.prune_history(keep_last=2)
    _run([agent], first, "one c")
    assert _texts(agent) == ["two", "one c"]


def test_a_resumed_run_keeps_and_later_removes_the_messages():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _run([agent], runs, "run 1")
    _run([agent], runs, "resumed", fresh=False)
    assert _texts(agent) == ["run 1", "resumed"]
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["run 2"]


def test_what_compaction_wrote_for_an_older_chat_stays():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _say(agent, "own one", "own two")
    with _run_histories(lambda: [agent], runs):
        agent.chat_history = [{"role": "user", "content": "summary"}, agent.chat_history[1]]
        _say(agent, "run 1")
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["summary", "own two", "run 2"]


@pytest.mark.parametrize("made_by_team, left", [(False, ["own chat", "run 2"]), (True, ["run 2"])])
def test_an_agent_given_to_a_task_during_the_run_keeps_its_own_chat(made_by_team, left):
    agent, agents, runs = Agent(instructions="x", output="silent"), [], {}
    _say(agent, "own chat")
    agent._made_by_team = made_by_team
    with _run_histories(lambda: agents, runs):
        agents.append(agent)  # what a task callback or agent_config does
    _run(agents, runs, "run 2")
    assert _texts(agent) == left


@pytest.mark.parametrize("attribute", ["content", "text"])
def test_a_guardrail_reads_the_text_of_a_reply_object(attribute):
    class Model:
        def get_response(self, prompt, **options):
            return type("Reply", (), {attribute: "PASS"})()

    assert LLMGuardrail("be nice", llm=Model())("hello") == (True, "hello")


def test_a_task_refuses_a_guardrail_setting_that_agent_refuses():
    with pytest.raises(ValueError, match="on_fail"):
        Task(description="d", guardrails=GuardrailConfig(validator=lambda out: (True, out), on_fail="raise"))


def test_git_root_instructions_and_rules_folder_can_share_a_name(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("from the file", encoding="utf-8")
    (tmp_path / ".praisonai" / "rules").mkdir(parents=True)
    (tmp_path / ".praisonai" / "rules" / "agents.md").write_text("from the folder", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "nested")
    rules = RulesManager(workspace_path=str(tmp_path / "nested"))._rules
    assert {"from the file", "from the folder"} <= {rule.content.strip() for rule in rules.values()}
