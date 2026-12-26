"""A scheduled job whose model call fails is a failed run, not an answer with the text "None"."""

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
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


@pytest.fixture
def provider(monkeypatch):
    """A model provider that rejects every request, first because of the key."""

    class Provider(BaseHTTPRequestHandler):
        status, code, text = 401, "invalid_api_key", "token expired"

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            data = json.dumps({"error": {"message": self.text, "code": self.code}}).encode()
            self.send_response(self.status)
            self.send_header("retry-after", "7200")
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    yield Provider
    server.shutdown()
    server.server_close()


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
def test_a_rejected_key_fails_the_run_of_botos(provider):
    from praisonai_bot.bots.botos import BotOS

    botos = BotOS()
    botos._bots = {"telegram": SimpleNamespace(get_agent=_agent)}
    job = ScheduleJob(name="brief", schedule=Schedule(kind="every", every_seconds=3600), message="hi")
    with pytest.raises(Exception, match="token expired"):
        asyncio.run(botos._execute_schedule_job(job))


class _Reply:
    """An agent that keeps the error of its last turn, but has no record of each turn."""

    def __init__(self, reply, error=None):
        self.reply, self._last_error = reply, error

    def chat(self, message, **_):
        return self.reply


def _rate_limited():
    error = RuntimeError("429 rate limit reached")
    error.retry_after = 7200
    return _Reply(None, error)


@pytest.mark.parametrize("older_core", [False, True])
def test_a_rate_limit_parks_the_job(tmp_path, monkeypatch, older_core):
    if older_core:
        monkeypatch.delattr("praisonaiagents.agent.chat_mixin.record_turns")
    result, sent, job = _run(tmp_path, _rate_limited())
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


def test_no_answer_and_no_error_sends_nothing(tmp_path):
    result, sent, _ = _run(tmp_path, _Reply(None))
    assert (result.status, result.result, sent) == ("succeeded", "", [])


@pytest.mark.parametrize("reply", ["fine", "None"])
def test_an_answer_is_sent(tmp_path, reply):
    """Also next to the old error of a turn that recovered."""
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
