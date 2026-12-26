"""A scheduled job whose model call fails is a failed run, not an answer with the text "None"."""

import asyncio
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.scheduler import ConfigYamlScheduleStore, ScheduleRunner
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class _Policy:
    deliver_on_failure = hold_on_rate_limit = True
    hold_slack_seconds, audit_dir = 60.0, None

    def scan_prompt(self, _text):
        return type("Scan", (), {"ok": True, "reason": None})

    def filter_tools(self, tools):
        return tools


def _run(tmp_path, agent, **fields):
    store, sent = ConfigYamlScheduleStore(str(tmp_path / "config.yaml")), []
    job = ScheduleJob(**{
        "name": "brief", "schedule": Schedule(kind="every", every_seconds=3600), "message": "hi",
        "delivery": DeliveryTarget.parse("telegram:7"), **fields,
    })
    store.add(job)
    executor = ScheduledAgentExecutor(
        runner=ScheduleRunner(store), agent_resolver=lambda _id: agent, run_policy=_Policy(),
        delivery_handler=lambda _target, text: sent.append(text) or True,
    )
    result = asyncio.run(executor._execute_one(job))
    (record,) = store.get_history(job.id)
    assert record.status == result.status
    return result, sent, store.get(job.id)


def _agent():
    return Agent(name="a", instructions="x", llm="gpt-4o-mini")


@pytest.mark.parametrize("session", ["isolated", "main"])
@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_rejected_key_is_a_failed_run(provider, tmp_path, session):
    result, sent, _ = _run(tmp_path, _agent(), session_target=session)
    assert (result.status, result.result) == ("failed", None)
    (alert,) = sent
    assert alert.startswith("⚠️ Scheduled job 'brief' failed:") and "token expired" in alert


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_the_error_of_an_agent_inside_a_wrapper_counts(provider, tmp_path):
    inner = _agent()
    wrapper = type("Wrapper", (), {"chat": lambda self, message: inner.chat(message)})()
    result, (alert,), _ = _run(tmp_path, wrapper)
    assert result.status == "failed" and "token expired" in alert


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("cut", [False, True])
def test_a_failed_or_cut_turn_fails_the_run_of_botos(provider, monkeypatch, cut):
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonai_bot.bots.botos import BotOS

    def stopped(*_args, **_kwargs):  # LiteLLM replies with a notice
        _active_turn_cancel.get()[2]["notice"] = "Task interrupted: timeout"
        return "Task interrupted: timeout"

    if cut:
        monkeypatch.setattr(Agent, "_custom_llm_get_response", stopped)
    agent = Agent(name="a", instructions="x", llm="openai/gpt-4o-mini") if cut else _agent()
    botos = BotOS()
    botos._bots = {"telegram": SimpleNamespace(get_agent=lambda: agent)}
    job = ScheduleJob(name="brief", schedule=Schedule(kind="every", every_seconds=3600), message="hi")
    with pytest.raises(Exception, match="interrupted: timeout" if cut else "token expired"):
        asyncio.run(botos._execute_schedule_job(job))


class _Reply:
    """An agent without a record of its turns: it answers, raises, or keeps the error like an older core."""

    def __init__(self, reply, error=None):
        self.reply, self._last_error = reply, error

    def chat(self, message, **_):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _rate_limited(older_core=False):
    error = RuntimeError("429 rate limit reached")
    error.retry_after = 7200
    return _Reply(None, error) if older_core else _Reply(error)


@pytest.mark.parametrize("older_core", [False, True])
def test_a_rate_limit_parks_the_job(tmp_path, monkeypatch, older_core):
    if older_core:
        monkeypatch.delattr("praisonaiagents.agent.chat_mixin.record_turns")
    result, sent, job = _run(tmp_path, _rate_limited(older_core))
    assert result.status == "failed"
    assert job.hold_until > time.time() + 7000
    assert len(sent) == 1 and "held until" in sent[0]


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_a_spent_quota_of_a_real_agent_parks_the_job(provider, tmp_path):
    provider.status, provider.code, provider.text = 429, "insufficient_quota", "You exceeded your current quota"
    result, (notice,), job = _run(tmp_path, _agent())
    assert result.status == "failed" and "held until" in notice
    assert job.hold_until > time.time() + 7000


@pytest.mark.parametrize("fields", [
    {"max_runs": 1},
    {"delete_after_run": True},
    {"schedule": Schedule(kind="at", at="2020-01-01T00:00:00")},
    {"until": (datetime.now() + timedelta(hours=1)).isoformat()},
], ids=["last-run", "one-time", "at", "ends-before"])
def test_a_job_that_does_not_run_again_is_not_held(tmp_path, fields):
    result, (alert,), _ = _run(tmp_path, _rate_limited(), **fields)
    assert result.status == "failed"
    assert alert == "⚠️ Scheduled job 'brief' failed: 429 rate limit reached"


@pytest.mark.parametrize("earlier", [None, RuntimeError("old")])
def test_no_answer_and_no_error_sends_nothing(tmp_path, earlier):
    result, sent, _ = _run(tmp_path, _Reply(None, earlier))
    assert (result.status, result.result, sent) == ("succeeded", "", [])


@pytest.mark.parametrize("reply", ["fine", "None"])
def test_an_answer_is_sent(tmp_path, reply):
    """Also next to the error of an earlier turn."""
    result, sent, _ = _run(tmp_path, _Reply(reply, RuntimeError("old")))
    assert (result.status, sent) == ("succeeded", [reply])


def test_the_error_of_an_overlapping_run_is_not_taken(tmp_path, monkeypatch):
    agent = _agent()

    def stopped_by_a_hook(*_args, **_kwargs):
        agent._last_error = RuntimeError("of the other run")
        return None

    monkeypatch.setattr(agent, "_chat_impl", stopped_by_a_hook)
    result, sent, _ = _run(tmp_path, agent)
    assert (result.status, sent) == ("succeeded", [])
