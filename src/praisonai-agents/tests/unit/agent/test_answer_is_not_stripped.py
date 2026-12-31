"""An answer keeps the spaces and line breaks the model wrote around it."""
import asyncio
import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ReflectionConfig
from praisonaiagents.rag.models import ContextPack
from tests.shared_cases.model_server import ModelServer

ANSWER = "  - one\n  - two\n"


@pytest.fixture(autouse=True)
def local_server_only(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no rules or memory of this machine
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")


def ask(mode, model, text):
    server = ModelServer([{"text": text}], lambda body: None)
    try:
        os.environ["OPENAI_BASE_URL"] = server.url
        agent = Agent(llm=model, output="silent")
        if mode == "chat":
            return agent.chat("a list")
        if mode == "achat":
            return asyncio.run(agent.achat("a list"))
        return "".join(agent.iter_stream("a list"))
    finally:
        server.close()


@pytest.mark.parametrize("model", ["gpt-4o-mini", "openai/local-model"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_spaces_around_an_answer_stay(mode, model):
    if "/" in model:
        pytest.importorskip("litellm")
    assert ask(mode, model, ANSWER) == ANSWER


@pytest.mark.parametrize("model", ["gpt-4o-mini", "openai/local-model"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_answer_of_only_spaces_is_empty(mode, model):
    if "/" in model:
        pytest.importorskip("litellm")
    assert ask(mode, model, "  \n ") == ""


def test_a_reflection_that_regenerates_only_spaces_gives_an_empty_answer():
    verdict = '{"reflection": "no", "satisfactory": "no"}'
    server = ModelServer([{"text": "first"}, {"text": verdict}, {"text": "  \n "}, {"text": verdict}],
                         lambda body: None)
    try:
        os.environ["OPENAI_BASE_URL"] = server.url
        agent = Agent(llm="gpt-4o-mini", output="silent",
                      reflection=ReflectionConfig(min_iterations=1, max_iterations=2))
        assert asyncio.run(agent.achat("a list")) == ""
        assert len(server.bodies) >= 3  # the answer was regenerated
    finally:
        server.close()


def test_an_answer_from_given_context_completes(monkeypatch):
    marked = []
    monkeypatch.setattr(Agent, "_mark_db_run_error", lambda self: marked.append(1))
    server = ModelServer([{"text": "from the context"}], lambda body: None)
    try:
        os.environ["OPENAI_BASE_URL"] = server.url
        agent = Agent(llm="gpt-4o-mini", output="silent")
        pack = ContextPack(context="the sky is blue", citations=[], query="colour?")
        assert agent.chat_with_context("colour?", pack) == "from the context"
        assert agent.last_stop_reason == "completed" and not marked
    finally:
        server.close()
