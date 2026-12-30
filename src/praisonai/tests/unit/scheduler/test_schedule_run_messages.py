"""``praisonai schedule run`` and the web host run jobs made with ``schedule add -m``."""

import asyncio
import functools

import pytest

from praisonaiagents import Agent
from praisonaiagents.scheduler import ConfigYamlScheduleStore
from praisonaiagents.scheduler.models import Schedule, ScheduleJob
from praisonai.integration.bridges.schedules_runner import _build_executor


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run one job without a model. Returns the result and what each agent saw."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    store = ConfigYamlScheduleStore(str(tmp_path / "config.yaml"))
    turns = []

    def chat(self, prompt, **kwargs):
        self.chat_history.append({"role": "user", "content": prompt})
        turns.append((self.llm, [m["content"] for m in self.chat_history], self.tools))
        return "the brief"

    monkeypatch.setattr(Agent, "chat", chat)
    executor = _build_executor(store)

    def _run(message="write the brief", **fields):
        job = ScheduleJob(name=message, schedule=Schedule(kind="every", every_seconds=60), message=message, **fields)
        store.add(job)
        return asyncio.run(executor._execute_one(job))

    _run.turns = turns
    return _run


def test_a_message_job_runs_with_a_plain_agent(run):
    result = run()
    assert (result.status, result.result, result.error) == ("succeeded", "the brief", None)
    assert run.turns[0][1] == ["write the brief"]
    assert not run.turns[0][2]


@pytest.mark.parametrize("fields, model", [
    ({"model": "gpt-9-test"}, "gpt-9-test"),
    ({"model": "openai/gpt-9-test"}, "openai/gpt-9-test"),
    ({"model": "gpt-9-test", "provider": "openai"}, "openai/gpt-9-test"),
    ({"model": "openai/gpt-9-test", "provider": "openai"}, "openai/gpt-9-test"),
    ({"model": "some/gpt-9-test", "provider": "openrouter"}, "openrouter/some/gpt-9-test"),
])
def test_the_model_of_the_job_is_used(run, fields, model):
    assert run(**fields).status == "succeeded"
    assert run.turns[0][0] == model


def test_an_unpinned_model_follows_the_default(run):
    assert run(model="gpt-9-test", pin_model=False).status == "succeeded"
    assert run.turns[0][0] != "gpt-9-test"


def test_two_jobs_do_not_share_a_conversation(run):
    run("first")
    run("second")
    assert [seen for _, seen, _ in run.turns] == [["first"], ["second"]]


def test_a_named_agent_fails_with_what_to_do(run):
    result = run(agent_id="support")
    assert result.status == "failed" and run.turns == []
    assert "'support'" in result.error and "praisonai gateway start" in result.error


def test_the_configuration_of_the_host_adds_no_tools_and_no_shared_memory(run, monkeypatch, tmp_path):
    from praisonaiagents.config import loader

    (tmp_path / "praisonai.toml").write_text(
        "[defaults]\nautonomy = true\nweb = true\n[defaults.memory]\nenabled = true\nhistory = true\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loader, "_config_cache", None)
    monkeypatch.setattr(Agent, "_merge_plugin_tools", lambda self: self.tools.append(print))
    built = []
    chat = Agent.chat
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: built.append(self) or chat(self, *a, **k))
    run("first")
    run("second")
    assert Agent(name="assistant").tools  # the configuration is in force
    assert [seen for _, seen, _ in run.turns] == [["first"], ["second"]]
    for agent in built:
        assert agent.tools == [] and not agent.autonomy_enabled
        assert not agent._history_enabled


def _lambda(agent_id):
    return agent_id


def _named_job(job):
    return job


def _positional_only(agent_id, job=None, /):
    return agent_id


@pytest.mark.parametrize("resolve", [_lambda, _named_job, _positional_only])
def test_a_resolver_that_does_not_ask_for_the_job_still_works(resolve):
    from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

    class _Runner:
        def mark_run(self, *a, **k):
            pass

    class _Agent:
        def chat(self, message):
            return message

    asked = []

    @functools.wraps(resolve)
    def resolver(*args, **kwargs):
        asked.append(resolve(*args, **kwargs))
        return _Agent()

    executor = ScheduledAgentExecutor(
        runner=_Runner(), agent_resolver=resolver,
    )
    job = ScheduleJob(name="j", schedule=Schedule(kind="every", every_seconds=60), message="hi", agent_id="a")
    assert asyncio.run(executor._execute_one(job)).result == "hi"
    assert asked == ["a"]
