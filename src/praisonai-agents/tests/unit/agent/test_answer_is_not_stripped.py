"""An answer keeps the spaces and line breaks the model wrote around it."""
import asyncio
import os

import pytest

from praisonaiagents import Agent
from tests.shared_cases.model_server import ModelServer

ANSWER = "  - one\n  - two\n"


@pytest.fixture(autouse=True)
def local_server_only(monkeypatch):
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
