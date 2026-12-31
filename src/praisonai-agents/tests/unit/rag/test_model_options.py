"""Options of a model call reach the model, in every call style, and never the store."""

import asyncio

import pytest

from praisonaiagents.rag import RAG, RAGConfig


class Store:
    def __init__(self):
        self.searches = []

    def search(self, query, **options):
        self.searches.append(options)
        return [{"text": "Refunds take 14 days.", "score": 1.0, "metadata": {}}]


class Model:
    """As the built-in LLM class: it has get_response() and no stream()."""

    def __init__(self):
        self.calls = []

    def get_response(self, prompt, verbose, stream, **options):
        self.calls.append(options)
        return "14 days"


class StreamingModel:
    def __init__(self):
        self.calls = []

    def stream(self, messages, **options):
        self.calls.append(options)
        yield "14 days"


async def _collect(stream):
    return "".join([part async for part in stream])


CALLS = {
    "query": lambda rag, **options: rag.query("Refunds?", **options).answer,
    "aquery": lambda rag, **options: asyncio.run(rag.aquery("Refunds?", **options)).answer,
    "stream": lambda rag, **options: "".join(rag.stream("Refunds?", **options)),
    "astream": lambda rag, **options: asyncio.run(_collect(rag.astream("Refunds?", **options))),
}


@pytest.mark.parametrize("style", CALLS)
def test_a_model_option_goes_to_the_model_only(style):
    store, model = Store(), Model()
    answer = CALLS[style](
        RAG(store, llm=model),
        user_id="u",
        temperature=0,
        max_tokens=50,
        max_completion_tokens=100,
        seed=None,
    )

    assert answer == "14 days"
    assert model.calls == [{"temperature": 0, "max_tokens": 50, "max_completion_tokens": 100}]
    assert store.searches == [{"limit": 5, "user_id": "u"}]


@pytest.mark.parametrize("style", CALLS)
def test_an_unknown_option_still_goes_to_the_store(style):
    store, model = Store(), Model()
    CALLS[style](RAG(store, llm=model), region="eu")

    assert store.searches == [{"limit": 5, "region": "eu"}]
    assert model.calls == [{}]


def test_a_model_that_streams_still_gets_every_other_option():
    store, model = Store(), StreamingModel()
    CALLS["stream"](RAG(store, llm=model), top_k=7, temperature=0.2, thinking=True)

    assert model.calls == [{"temperature": 0.2, "thinking": True}]
    assert store.searches == [{"limit": 7, "thinking": True}]


@pytest.mark.parametrize("method", ["retrieve", "get_citations"])
def test_a_search_without_an_answer_drops_model_options(method):
    store = Store()
    getattr(RAG(store, llm=Model()), method)("Refunds?", temperature=0.2)

    assert store.searches == [{"limit": 5}]


def test_a_saved_configuration_keeps_its_model():
    assert RAGConfig.from_dict(RAGConfig(model="gpt-5.5").to_dict()).model == "gpt-5.5"
    assert RAGConfig.from_dict({}).model is None


@pytest.mark.parametrize("style", CALLS)
def test_the_answer_model_of_an_agent_takes_every_model_option(monkeypatch, tmp_path, style):
    from praisonaiagents import Agent
    from praisonaiagents.agent.agent import _AgentAnswerModel

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini")
    asked = []
    monkeypatch.setattr(agent, "_chat_completion",
                        lambda messages, **kwargs: asked.append(kwargs["temperature"]) or "14 days")
    rag = RAG(knowledge=Store(), llm=_AgentAnswerModel(agent))

    assert CALLS[style](rag, temperature=0.3, max_tokens=50, top_p=0.5) == "14 days"
    assert asked == [0.3]
